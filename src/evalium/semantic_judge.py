"""Isolated post-freeze semantic judging of frozen tests.

The judge is a separate model call with a wider evidence view than the generator
(issue, diff, checklist, blind expectation, execution and discrimination outcomes)
but no origin labels. Its ballot is written in the same format as a human ballot so
``review-score`` can consume it; agreement with humans remains a separate calibration
question and is not assumed here.
"""
import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.llm import Message
from pydantic import BaseModel, ConfigDict, Field

from .generation.runtime import create_model
from .generation.tools.feedback import Feedback
from .observability import span
from .provider import Provider
from .results import write_json
from .review import RUBRIC, fingerprint
from .study import read_frozen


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
        scenarios = [Scenario.model_validate(row) for row in data["scenarios"]]
        blind = str(data["blind_expected"]).strip()
        if not blind:
            raise ValueError("empty blind expectation")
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


def _execution_evidence(experiment_dir, packet, key):
    frozen = read_frozen(experiment_dir / "frozen")
    reports = {}
    for entry in frozen:
        reports[entry["report_sha256"]] = json.loads(
            (experiment_dir / "frozen" / entry["report"]).read_bytes())

    discrimination = {}
    panels_dir = experiment_dir / "panels"
    if panels_dir.is_dir():
        for path in sorted(panels_dir.rglob("discrimination.json")):
            doc = json.loads(path.read_text())
            for candidate in doc.get("candidates", []):
                discrimination[(candidate.get("arm"), candidate.get("model"))] = {
                    variant_id: row.get("outcome")
                    for variant_id, row in candidate.get("variants", {}).items()
                }

    comparison = {}
    comparison_path = experiment_dir / "developer" / "comparison.json"
    if comparison_path.is_file():
        for row in json.loads(comparison_path.read_text()):
            comparison[row["instance"]] = row

    evidence = {}
    for code, owners in key["owners"].items():
        blocks = []
        for owner in owners:
            if owner["origin"] == "generated":
                report = reports.get(owner["report_sha256"], {})
                score = report.get("score", {})
                coverage = {}
                for scope, files in (score.get("coverage_scopes") or {}).items():
                    coverage[scope] = {
                        "hit": sum(len(v.get("hit", [])) for v in files.values()) if files else None,
                        "eligible": sum(len(v.get("eligible", [])) for v in files.values()) if files else None,
                    }
                if not coverage and score.get("changed_coverage"):
                    coverage["changed_lines"] = {
                        "hit": sum(len(v.get("hit", [])) for v in score["changed_coverage"].values()),
                        "eligible": sum(len(v.get("eligible", [])) for v in score["changed_coverage"].values()),
                    }
                statuses = {}
                for obs in score.get("observations", []):
                    statuses.setdefault(obs.get("revision"), []).append(obs.get("status"))
                blocks.append({
                    "kind": "generated_candidate",
                    "repeat_statuses": statuses,
                    "p2p_passed": (score.get("p2p") or {}).get("passed"),
                    "verdict": score.get("verdict"),
                    "assertion_audit": (score.get("assertion_audit") or {}).get("status"),
                    "coverage": coverage,
                    "discrimination": discrimination.get((owner.get("arm"), owner.get("model")), {}),
                })
            else:
                row = comparison.get(owner["instance"], {})
                blocks.append({
                    "kind": "developer_candidate",
                    "repeatable_offline_flip": bool(row.get("developer_relevant_tests")),
                    "relevant_tests": len(row.get("developer_relevant_tests", [])),
                    "all_developer_tests": len(row.get("developer_tests", [])),
                })
        evidence[code] = blocks
    return evidence


def judge_experiment(experiment_dir, provider: Provider, reviewer="deepseek-judge"):
    experiment_dir = Path(experiment_dir)
    packet = json.loads((experiment_dir / "review" / "packet.json").read_text())
    key = json.loads((experiment_dir / "review" / "operator-key.json").read_text())
    if fingerprint(packet) != key["packet_id"]:
        raise ValueError("Review packet changed since preparation")
    llm = create_model(provider)
    llm._call_limit = 3 * (len(packet["problems"]) + len(packet["items"])) + 10
    instructions = _instructions("semantic_judge.md")
    execution = _execution_evidence(experiment_dir, packet, key)

    checklists = {}
    for instance, problem in packet["problems"].items():
        checklists[instance] = build_checklist(llm, problem["issue"])

    (tool,) = RecordRatingTool.create()
    ratings, details = {}, {}
    for code, item in sorted(packet["items"].items()):
        problem = packet["problems"][item["instance"]]
        checklist = checklists[item["instance"]]
        payload = {
            "issue": problem["issue"],
            "production_diff": problem["production_diff"],
            "scenario_checklist": checklist.get("scenarios", []),
            "blind_expected": checklist.get("blind_expected", ""),
            "test_source": item["source"],
            "base_failure": item["base_failure"],
            "execution": execution.get(code, []),
        }
        with span("judge.rating", instance=item["instance"]):
            arguments, response = _call(llm, instructions, payload, tool)
        rating = parse_rating(arguments or {})
        if rating is None:
            ratings[code] = {"relation": "uncertain", "expectation_basis": "unknown",
                             "failure_cause": "uncertain", "behaviors": ["insufficient_evidence"],
                             "rationale": "Judge response was invalid or missing; routed to uncertainty."}
            details[code] = {"status": "invalid_response", "response_id": getattr(response, "id", None)}
        else:
            ratings[code] = {
                "relation": rating.relation,
                "expectation_basis": rating.expectation_basis,
                "failure_cause": rating.failure_cause,
                "behaviors": rating.behaviors,
                "rationale": rating.rationale,
            }
            details[code] = {"status": "rated", "confidence": rating.confidence,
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
        "model": provider.model,
        "items": len(ratings),
        "invalid_responses": sum(1 for row in details.values() if row.get("status") != "rated"),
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
    write_json(experiment_dir / "review" / "judge-report.json", summary)
    return summary
