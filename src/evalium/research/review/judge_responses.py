"""Tool schemas and validation of independent semantic judgments."""
import json
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...generation.tools.feedback import Feedback
from .ballots import RUBRIC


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
