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
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .generation.runtime import create_model
from .generation.tools.feedback import Feedback
from .observability import span
from .provider import Provider
from .artifacts import write_json
from .review import RUBRIC, fingerprint, validated_packet
from .review_checkpoint import ReviewJournal, reservation, review_lock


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


class ForecastAction(RatingAction):
    survival_probability: float = Field(ge=0, le=1, strict=True)
    forecast_reason: str = Field(min_length=4, max_length=500)


class RecordForecastTool(ToolDefinition[ForecastAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [cls(description="Record an independent gap forecast and semantic rating.",
                    action_type=ForecastAction, observation_type=Feedback)]


class RecordRatingTool(ToolDefinition[RatingAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [cls(description="Record the semantic rating of one frozen test.",
                    action_type=RatingAction, observation_type=Feedback)]


def _instructions(name):
    return files("evalium.generation.prompts").joinpath(name).read_text()


def _call(llm, instructions, payload, tool, *, auto=False):
    response = llm.generate(
        messages=[
            Message(role="system", content=instructions),
            Message(role="user", content=json.dumps(payload, ensure_ascii=False)),
        ],
        tools=[tool],
        tool_choice="auto" if auto else {"type": "function", "function": {"name": tool.name}},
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


def build_checklist(llm, issue, *, auto=False):
    instructions = _instructions("scenario_checklist.md")
    lines = issue.splitlines()
    with span("judge.checklist"):
        (tool,) = RecordChecklistTool.create()
        arguments, response = _call(llm, instructions,
                                    {"issue_lines": dict(enumerate(lines, 1))}, tool, auto=auto)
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
    if any(not label.strip() for label in rating.behaviors) or not rating.rationale.strip():
        return None
    return rating


def parse_forecast(arguments):
    """Treat provider-injected fields like the semantic parser. Never guess a probability."""
    try:
        data = {k: v for k, v in arguments.items() if k in ForecastAction.model_fields}
        result = ForecastAction.model_validate(data)
        if not result.forecast_reason.strip():
            return {"forecast": None, "forecast_error": "empty_reason"}
    except ValidationError as exc:
        fields = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]})
        return {"forecast": None, "forecast_error": "invalid_fields:" + ",".join(fields)}
    return {"forecast": {"probability": result.survival_probability, "reason": result.forecast_reason}}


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


def judge_experiment(experiment_dir, provider: Provider, reviewer="deepseek-judge", *,
                     output_dir=None, budget_usd=None, resume=True, tool_choice="forced", forecast=False):
    experiment_dir = Path(experiment_dir)
    if tool_choice not in {"auto", "forced"} or not reviewer.strip():
        raise ValueError("Invalid semantic reviewer or tool choice")
    packet, key = validated_packet(experiment_dir)
    output = Path(output_dir) if output_dir is not None else experiment_dir / "review"
    instructions = _instructions("semantic_judge.md")
    if forecast:
        task, submit = instructions.rsplit("Submit exactly one", 1)
        instructions = (task + _instructions("survival_forecast.md") + "\nSubmit exactly one"
                        + submit.replace("record_rating", "record_forecast"))
    settings = provider.runtime_settings()
    identity = {"packet": key["packet_id"], "freeze": key.get("freeze_digest"),
                "model": provider.model, "reviewer": reviewer, "tool_choice": tool_choice,
                "settings": settings if isinstance(settings, dict) else {},
                "pricing": provider.pricing if isinstance(provider.pricing, dict) else {},
                "instructions": instructions, "checklist": _instructions("scenario_checklist.md"),
                "schema": [(ForecastAction if forecast else RatingAction).model_json_schema(), ChecklistAction.model_json_schema()]}
    if forecast:
        identity["forecast_protocol"] = "blind-forecast-v2"
    required = reservation(provider, len(packet["problems"]) + len(packet["items"]), budget_usd)
    with review_lock(output):
        journal = ReviewJournal(output, identity, resume)
        return _judge(packet, key, provider, reviewer, output, instructions, journal, required, tool_choice, forecast)


def _judge(packet, key, provider, reviewer, output, instructions, journal, required, tool_choice, forecast):
    llm = create_model(provider)
    options = {"auto": True} if tool_choice == "auto" else {}
    checklists = {}
    for instance, problem in packet["problems"].items():
        checklists[instance] = journal.execute(
            llm, "issue:" + instance, lambda: build_checklist(llm, problem["issue"], **options)
        )

    (tool,) = (RecordForecastTool if forecast else RecordRatingTool).create()
    ratings, details = {}, {}
    for code, item in sorted(packet["items"].items()):
        problem = packet["problems"][item["instance"]]
        checklist = checklists[item["instance"]]
        response_id = rating = None
        status = "invalid_response"
        try:
            payload = blind_payload(problem, item, checklist)
        except (ValueError, SyntaxError):
            status = "unreviewable_source"
        else:
            if checklist["status"] != "ok":
                status = "invalid_checklist"
            else:
                def request():
                    with span("judge.rating", instance=item["instance"]):
                        arguments, response = _call(llm, instructions, payload, tool, **options)
                    parsed = parse_rating(arguments or {})
                    extra = parse_forecast(arguments) if forecast and parsed else {}
                    return {"rating": parsed.model_dump() if parsed else None, **extra,
                            "response_id": getattr(response, "id", None)}

                record = journal.execute(llm, "rating:" + code + ":" + fingerprint(payload), request)
                response_id = record["response_id"]
                rating = parse_rating(record["rating"] or {})
                if rating and set(rating.scenario_ids) - {s["id"] for s in checklist["scenarios"]}:
                    rating = None
        if rating is None:
            ratings[code] = {"unrated": status, "relation": "uncertain", "expectation_basis": "unknown",
                             "failure_cause": "uncertain", "behaviors": ["insufficient_evidence"],
                             "rationale": {
                                 "unreviewable_source": "Blind review requires one parseable test method.",
                                 "invalid_checklist": "The issue checklist could not be grounded in the issue.",
                                 "invalid_response": "The judge returned a missing or invalid rating.",
                             }[status]}
            details[code] = {"status": status, "response_id": response_id}
        else:
            ratings[code] = {
                "relation": rating.relation,
                "expectation_basis": rating.expectation_basis,
                "failure_cause": rating.failure_cause,
                "behaviors": rating.behaviors,
                "rationale": rating.rationale,
            }
            details[code] = {"status": "rated", "confidence": rating.confidence,
                             **({k: v for k, v in record.items() if k in {"forecast", "forecast_error"}} if forecast else {}),
                             "readability": rating.readability,
                             "scenario_ids": rating.scenario_ids,
                             "response_id": response_id}

    ballot = {"packet_id": key["packet_id"], "reviewer": reviewer, "ratings": ratings}
    write_json(output / "judge-ballot.json", ballot)
    write_json(output / "scenario-checklist.json", {
        "packet_id": key["packet_id"], "checklists": checklists,
        "prompt_sha256": sha256(instructions.encode()).hexdigest(),
    })
    usage = journal.usage()
    totals = usage["reported_token_totals"]
    prompt_rate = provider.token_rate("prompt")
    completion_rate = provider.token_rate("completion")
    estimate = None
    if usage["usage_complete"] and prompt_rate is not None and completion_rate is not None:
        estimate = totals["prompt_tokens"] * prompt_rate + totals["completion_tokens"] * completion_rate
        estimate += usage["dispatches"] * (provider.token_rate("request") or 0)
    summary = {
        "reviewer": reviewer,
        "ballot_sha256": sha256((output / "judge-ballot.json").read_bytes()).hexdigest(),
        "evidence_protocol": "blind-forecast-v2" if forecast else "blind-method-v4", "tool_choice": tool_choice,
        "packet_id": key["packet_id"], "reserved_cost_usd": required,
        "model": provider.model,
        "items": len(ratings),
        "invalid_responses": sum(row["status"] == "invalid_response" for row in details.values()),
        "unrated_by_reason": {reason: sum(row["status"] == reason for row in details.values())
                              for reason in sorted({r["status"] for r in details.values()} - {"rated"})},
        **usage,
        "estimated_cost_usd_without_cache_discount": estimate,
        "details": details,
    }
    if forecast:
        summary["missing_forecasts"] = sum(not r.get("forecast") for r in details.values())
    summary["accepted"] = sum(1 for row in ratings.values()
                               if row["relation"] == "direct"
                               and row["expectation_basis"] in {"issue", "documented_api", "preexisting_behavior"}
                               and row["failure_cause"] == "intended_behavior")
    summary["unrated"] = sum(summary["unrated_by_reason"].values())
    summary["uncertain"] = sum(
        1 for row in ratings.values() if "unrated" not in row and (
            row["relation"] == "uncertain" or row["failure_cause"] == "uncertain"
            or row["expectation_basis"] == "unknown"
        )
    )
    summary["rejected"] = len(ratings) - summary["accepted"] - summary["uncertain"] - summary["unrated"]
    for origin in ("generated", "developer"):
        codes = {code for code, owners in key.get("owners", {}).items() if any(o["origin"] == origin for o in owners)}
        summary.setdefault("readability_by_origin", {})[origin] = {
            label: sum(details[code].get("readability", "uncertain") == label for code in codes)
            for label in ("clear", "requires_inference", "uncertain")
        }
    write_json(output / "judge-report.json", summary)
    return summary
