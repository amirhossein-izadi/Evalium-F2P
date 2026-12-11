"""Isolated post-freeze semantic judging of frozen tests.

Each vote sees only the public problem, a normalized method and its base error.
Operator attribution and panel outcomes stay outside the rating call.
"""
import ast
from textwrap import dedent
import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.llm import Message
from pydantic import BaseModel, ConfigDict, Field

from .generation.runtime import create_model
from .generation.tools.feedback import Feedback
from .observability import span
from .provider import Provider
from .artifacts import write_json
from .review import RUBRIC, validated_packet


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=40)
    evidence_line: int = Field(ge=1, strict=True)
    observable: str = Field(min_length=4, max_length=450)
    trigger: str = Field(min_length=4, max_length=450)
    expected: str = Field(min_length=4, max_length=450)


class ChecklistAction(Action):
    scenarios: list[Scenario] = Field(min_length=1, max_length=12)
    blind_expected: str = Field(min_length=4, max_length=1200)


class RecordChecklistTool(ToolDefinition[ChecklistAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [cls(description="Record an issue-only scenario checklist and blind expected behavior.",
                    action_type=ChecklistAction, observation_type=Feedback)]


class RatingAction(Action):
    relation: str = Field(description="direct, adjacent, unrelated, or uncertain")
    expectation_basis: str = Field(description="issue, documented_api, preexisting_behavior, implementation_only, or unknown")
    failure_cause: str = Field(description="intended_behavior, other_behavior, environment, or uncertain")
    behaviors: list[str] = Field(min_length=1, max_length=12)
    scenario_ids: list[str] = Field(default_factory=list, max_length=12)
    rationale: str = Field(min_length=10, max_length=1500)
    confidence: float = Field(ge=0.0, le=1.0)
    readability: Literal["clear", "requires_inference", "uncertain"] = "uncertain"


class RecordRatingTool(ToolDefinition[RatingAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [cls(description="Record the semantic rating of one frozen test.",
                    action_type=RatingAction, observation_type=Feedback)]


def _instructions(name):
    return files("evalium.generation.prompts").joinpath(name).read_text()


def _call(llm, instructions, payload, tool):
    response = llm.generate(
        messages=[
            Message(role="system", content=instructions),
            Message(role="user", content=json.dumps(payload, ensure_ascii=False)),
        ],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": tool.name}},
    )
    calls = response.message.tool_calls or []
    if len(calls) != 1 or calls[0].name != tool.name:
        return None, response
    try:
        return json.loads(calls[0].arguments), response
    except (ValueError, TypeError):
        return None, response


def parse_checklist(arguments, issue_lines):
    try:
        data = arguments if isinstance(arguments, dict) else json.loads(arguments)
        checklist = ChecklistAction.model_validate({key: data[key] for key in ("scenarios", "blind_expected")})
        scenarios = checklist.scenarios
        blind = checklist.blind_expected.strip()
        if not blind or len({s.id for s in scenarios}) != len(scenarios):
            raise ValueError("Missing expectation or duplicate scenario")
    except (ValueError, KeyError, TypeError):
        return {"status": "invalid_response", "scenarios": [], "blind_expected": ""}
    valid = []
    for scenario in scenarios:
        if scenario.evidence_line > len(issue_lines) or not issue_lines[scenario.evidence_line - 1].strip():
            return {"status": "unsupported_quote", "scenarios": [], "blind_expected": ""}
        valid.append({**scenario.model_dump(), "evidence": issue_lines[scenario.evidence_line - 1]})
    return {"status": "ok", "scenarios": valid, "blind_expected": blind}


def build_checklist(llm, issue):
    instructions = _instructions("scenario_checklist.md")
    lines = issue.splitlines()
    with span("judge.checklist"):
        (tool,) = RecordChecklistTool.create()
        arguments, response = _call(llm, instructions,
                                    {"issue_lines": dict(enumerate(lines, 1))}, tool)
    result = parse_checklist(arguments or {}, lines)
    return {**result, "prompt_sha256": sha256(instructions.encode()).hexdigest(),
            "response_id": getattr(response, "id", None)}


def parse_rating(arguments):
    try:
        data = arguments if isinstance(arguments, dict) else json.loads(arguments)
        if not isinstance(data, dict):
            return None
        # Providers may add harmless summary fields; judge only the rubric fields.
        data = {key: value for key, value in data.items() if key in RatingAction.model_fields}
        rating = RatingAction.model_validate(data)
    except (ValueError, KeyError, TypeError):
        return None
    if (rating.relation not in RUBRIC["relation"]
            or rating.expectation_basis not in RUBRIC["expectation_basis"]
            or rating.failure_cause not in RUBRIC["failure_cause"]):
        return None
    return rating


def blind_payload(problem, item, checklist):
    """Allowlist common evidence. One call per distinct item, independent of its owners."""
    tree = ast.parse(dedent(item["source"]))
    methods = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name.startswith("test")]
    if len(methods) != 1:
        raise ValueError("Expected one reviewable test method")
    method, = methods
    method.name = "test_behavior"
    if ast.get_docstring(method, clean=False) is not None:
        method.body = method.body[1:] or [ast.Pass()]
    error = item["base_failure"]["exception"]
    return {"issue": problem["issue"], "production_diff": problem["production_diff"],
            "scenario_checklist": checklist["scenarios"], "blind_expected": checklist["blind_expected"],
            "test_source": ast.unparse(method), "base_exception": error}


def judge_experiment(experiment_dir, provider: Provider, reviewer="deepseek-judge"):
    experiment_dir = Path(experiment_dir)
    packet, key = validated_packet(experiment_dir)
    llm = create_model(provider)
    llm._call_limit = 3 * (len(packet["problems"]) + len(packet["items"])) + 10
    instructions = _instructions("semantic_judge.md")

    checklists = {}
    for instance, problem in packet["problems"].items():
        checklists[instance] = build_checklist(llm, problem["issue"])

    (tool,) = RecordRatingTool.create()
    ratings, details = {}, {}
    for code, item in sorted(packet["items"].items()):
        problem = packet["problems"][item["instance"]]
        checklist = checklists[item["instance"]]
        response = rating = None
        status = "invalid_response"
        try:
            payload = blind_payload(problem, item, checklist)
        except (ValueError, SyntaxError):
            status = "unreviewable_source"
        else:
            if checklist["status"] != "ok":
                status = "invalid_checklist"
            else:
                with span("judge.rating", instance=item["instance"]):
                    arguments, response = _call(llm, instructions, payload, tool)
                rating = parse_rating(arguments or {})
                if rating and set(rating.scenario_ids) - {s["id"] for s in checklist["scenarios"]}:
                    rating = None
        if rating is None:
            ratings[code] = {"relation": "uncertain", "expectation_basis": "unknown",
                             "failure_cause": "uncertain", "behaviors": ["insufficient_evidence"],
                             "rationale": {
                                 "unreviewable_source": "Blind review requires one parseable test method.",
                                 "invalid_checklist": "The issue checklist could not be grounded in the issue.",
                                 "invalid_response": "The judge returned a missing or invalid rating.",
                             }[status]}
            details[code] = {"status": status, "response_id": getattr(response, "id", None)}
        else:
            ratings[code] = {
                "relation": rating.relation,
                "expectation_basis": rating.expectation_basis,
                "failure_cause": rating.failure_cause,
                "behaviors": rating.behaviors,
                "rationale": rating.rationale,
            }
            details[code] = {"status": "rated", "confidence": rating.confidence,
                             "readability": rating.readability,
                             "scenario_ids": rating.scenario_ids,
                             "response_id": getattr(response, "id", None)}

    ballot = {"packet_id": key["packet_id"], "reviewer": reviewer, "ratings": ratings}
    write_json(experiment_dir / "review" / "judge-ballot.json", ballot)
    write_json(experiment_dir / "review" / "scenario-checklist.json", {
        "packet_id": key["packet_id"], "checklists": checklists,
        "prompt_sha256": sha256(instructions.encode()).hexdigest(),
    })
    usage = getattr(getattr(llm, "metrics", None), "token_usages", []) or []
    totals = {name: sum(getattr(row, name, 0) or 0 for row in usage) for name in
              ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")}
    prompt_rate = provider.token_rate("prompt")
    completion_rate = provider.token_rate("completion")
    estimate = None
    if prompt_rate is not None and completion_rate is not None:
        estimate = totals["prompt_tokens"] * prompt_rate + totals["completion_tokens"] * completion_rate
    summary = {
        "reviewer": reviewer,
        "evidence_protocol": "blind-method-v3",
        "model": provider.model,
        "items": len(ratings),
        "invalid_responses": sum(row["status"] == "invalid_response" for row in details.values()),
        "unrated_by_reason": {reason: sum(row["status"] == reason for row in details.values())
                              for reason in sorted({r["status"] for r in details.values()} - {"rated"})},
        "dispatches": len(getattr(llm, "_dispatches", [])),
        "reported_token_totals": totals,
        "estimated_cost_usd_without_cache_discount": estimate,
        "details": details,
    }
    summary["accepted"] = sum(1 for row in ratings.values()
                               if row["relation"] == "direct"
                               and row["expectation_basis"] in {"issue", "documented_api", "preexisting_behavior"}
                               and row["failure_cause"] == "intended_behavior")
    summary["uncertain"] = sum(1 for row in ratings.values()
                                if row["relation"] == "uncertain" or row["failure_cause"] == "uncertain"
                                or row["expectation_basis"] == "unknown")
    summary["rejected"] = len(ratings) - summary["accepted"] - summary["uncertain"]
    for origin in ("generated", "developer"):
        codes = {code for code, owners in key.get("owners", {}).items() if any(o["origin"] == origin for o in owners)}
        summary.setdefault("readability_by_origin", {})[origin] = {
            label: sum(details[code].get("readability", "uncertain") == label for code in codes)
            for label in ("clear", "requires_inference", "uncertain")
        }
    write_json(experiment_dir / "review" / "judge-report.json", summary)
    return summary
