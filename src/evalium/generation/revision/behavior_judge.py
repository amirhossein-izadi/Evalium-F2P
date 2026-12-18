"""One read-only structured review, charged to the revision writer's existing dispatch ledger."""

import json
import tomllib
from functools import cache
from hashlib import sha256
from importlib.resources import files

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.llm import Message
from pydantic import BaseModel, ConfigDict, Field

from ...observability import span
from ..tools.feedback import Feedback


@cache
def judge_guidance():
    return tomllib.loads(
        files("evalium.generation.prompts").joinpath("judge_protocol.toml").read_text()
    )


class Gap(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    evidence_line: int = Field(
        ge=1,
        strict=True,
        description="One-based line number from the supplied public issue",
    )
    input: str = Field(min_length=4, max_length=450)
    expected: str = Field(min_length=4, max_length=450)
    why_missed: str = Field(min_length=4, max_length=450)


class ReviewAction(Action):
    gap: Gap | None = Field(
        description="A single evidence-backed missing assertion, or null if the draft is sufficient."
    )


class RecordReviewTool(ToolDefinition[ReviewAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [
            cls(
                description="Record one pre-freeze review of the proposed regression test.",
                action_type=ReviewAction,
                observation_type=Feedback,
            )
        ]


def parse_gap(arguments, issue_lines, gap_type=Gap):
    try:
        gap = json.loads(arguments)["gap"]
        if gap is None:
            return {"status": "abstain"}
        gap = gap_type.model_validate(gap)
    except (ValueError, KeyError, TypeError):
        return {"status": "invalid_response"}
    if (
        gap.evidence_line > len(issue_lines)
        or not issue_lines[gap.evidence_line - 1].strip()
    ):
        return {"status": "unsupported_quote"}
    return {
        "status": "gap",
        "evidence": issue_lines[gap.evidence_line - 1],
        **gap.model_dump(),
    }


def review_draft(llm, issue, patch, candidate, *, rivals=None, contract=False, challenges=(), compact=False):
    if contract:
        from .contract_review import ContractGap, RecordContractTool, draft_signals, parse_contract
    challenge = contract and rivals is not None
    if challenge:
        from ..rivals.contract_probe import CompactGap, RecordChallengeTool, TrainingGap

    if contract:
        filename = "contract_challenge.md" if challenge else "contract_review.md"
    else:
        filename = "behavior_judge.md" if rivals is None else "executable_review.md"
    if compact:
        if not challenge:
            raise ValueError("Compact review requires a training challenge")
        filename = "compact_challenge.md"
        # Opaque IDs stay in the local ledger. The model selects by 1-based index.
        rivals = [{k: v for k, v in edit.items() if k != "id"} for edit in rivals]
    instructions = files("evalium.generation.prompts").joinpath(filename).read_text()
    issue_lines = issue.splitlines()
    state = json.dumps(
        {
            "issue_lines": dict(enumerate(issue_lines, 1)),
            "production_diff": patch,
            **({"historical_hypotheses_to_check_against_issue": challenges} if challenges else {}),
            **({"draft_lines": dict(enumerate(candidate.splitlines(), 1))} if contract else {"draft": candidate}),
            **({"review_hints": draft_signals(patch, candidate)} if contract and not compact else {}),
            **({"possible_edits": rivals} if rivals is not None else {}),
        },
        ensure_ascii=False, separators=(",", ":") if compact else None,
    )
    before = len(llm._dispatches)
    with span("agent.behavior_judge", arm="judge") as fields:
        if contract:
            definition = RecordChallengeTool if challenge else RecordContractTool
        else:
            definition = RecordReviewTool if rivals is None else RecordProbeTool
        tool, = definition.create(compact=True) if compact else definition.create()
        response = llm.generate(
            messages=[
                Message(role="system", content=instructions),
                Message(role="user", content=state),
            ],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": tool.name}},
        )
        calls = response.message.tool_calls or []
        result = {"status": "invalid_response"}
        if len(calls) == 1 and calls[0].name == tool.name:
            if contract:
                schema = CompactGap if compact else TrainingGap if challenge else ContractGap
                result = parse_contract(calls[0].arguments, issue_lines, candidate, schema)
            else:
                result = parse_gap(calls[0].arguments, issue_lines, Gap if rivals is None else ProbeGap)
        if compact and result["status"] == "invalid_response":
            result["invalid_reason"] = (
                "wrong_call_count" if len(calls) != 1 else
                "wrong_tool" if calls[0].name != tool.name else "invalid_arguments"
            )
        fields["outcome"] = result["status"]
    return {
        **result,
        "prompt_sha256": sha256(instructions.encode()).hexdigest(),
        "input_sha256": sha256(state.encode()).hexdigest(),
        "response_id": response.id,
        "finish_reason": (response.raw_response.choices[0].finish_reason if hasattr(response.raw_response, "choices")
                          else response.raw_response.status),
        "dispatches": len(llm._dispatches) - before,
    }


def feedback(review):
    if review["status"] != "gap":
        return ""
    if "change" in review:
        keys = ("change", "issue_quote", "draft_quote", "input", "predicate", "allowed_variation")
        return "\n" + files("evalium.generation.prompts").joinpath("contract_feedback.md").read_text() + json.dumps(
            {key: review[key] for key in keys}, ensure_ascii=False)
    evidence = {key: review[key] for key in ("evidence", *Gap.model_fields)}
    return (
        "\n"
        + judge_guidance()["writer_feedback"]
        + "\n"
        + json.dumps(evidence, ensure_ascii=False)
    )


class ProbeGap(Gap):
    rival_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    probe: str = Field(min_length=1, max_length=5000, description="Complete unittest source")


class ProbeAction(Action):
    gap: ProbeGap | None


class RecordProbeTool(ToolDefinition[ProbeAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [cls(description="Submit one executable behavioral gap or abstain.",
                    action_type=ProbeAction, observation_type=Feedback)]
