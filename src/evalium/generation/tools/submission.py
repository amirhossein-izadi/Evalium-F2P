import json
from pathlib import Path

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field

from ...case import sha
from ...evaluation import screening_verdict
from ...observability import span
from ...sandbox import Sandbox
from ..selection import coverage_feedback
from ..triage import writer_triage
from .feedback import Feedback


REPAIR_HINTS = {
    "infrastructure_failure": "Keep the oracle unchanged. Diagnose the execution environment.",
    "invalid_candidate": "Resolve syntax, imports, or test discovery on head before changing the assertion.",
    "inconsistent_replays": "Make the inputs and setup deterministic before changing the oracle.",
    "fails_on_fixed_revision": "Repair setup first. Derive the expected behavior from the issue.",
    "passes_on_both": "Preserve the working setup and choose an input that distinguishes the issue behavior.",
    "unattributed_failure": "Make the base failure come from the intended behavioral check.",
}


class SubmitTest(Action):
    behavior: str = Field(min_length=10, max_length=1500, description="Setup, expected public behavior, and why the issue requires it")
    source: str = Field(min_length=1, max_length=10000, description="Complete Python file defining one unittest test method")


class CandidateReviewer(ToolExecutor):
    def __init__(self, sandbox: Sandbox, output: Path, guided: bool, *,
                 feedback_policy=None, grounded_tools=False, adaptive_writer=False):
        self.sandbox = sandbox
        self.output = output
        self.guided = guided
        self.feedback_policy = feedback_policy
        self.adaptive_writer = adaptive_writer
        self.symbol_index = None
        if grounded_tools:
            from .symbols import SymbolIndex

            self.symbol_index = SymbolIndex(sandbox.case.base, sandbox.case.head,
                                            sandbox.case.instance.context, sandbox.changed)
        self.attempts = []
        self.limit = 2

    @span("tool.submit_test")
    def __call__(self, action: SubmitTest, conversation=None) -> Feedback:
        if len(self.attempts) >= self.limit:
            return Feedback(payload="The candidate submission limit has been reached.")
        candidate = action.source.encode()
        artifact = f"candidate-{len(self.attempts) + 1}.py"
        (self.output / artifact).write_bytes(candidate)
        verification = self.sandbox.verify(candidate, repeats=2)
        row = {
            "artifact": artifact, "sha256": sha(candidate),
            "behavior": action.behavior, **verification,
        }
        self.attempts.append(row)
        self.save_screening()
        observations = verification["observations"]
        feedback = {
            "behavioral_candidate": verification["behavioral_candidate"],
            "screening_verdict": screening_verdict(verification),
            "base_failure_kind": verification.get("failure_kind"),
            "base": [r["status"] for r in observations if r["revision"] == "base"],
            "head": [r["status"] for r in observations if r["revision"] == "head"],
        }
        for side in ("base", "head"):
            first = next(ob for ob in observations if ob["revision"] == side)
            if self.symbol_index is not None:
                from .diagnostics import diagnostic

                feedback[f"first_{side}_failure"] = diagnostic(first, self.symbol_index)
            elif self.feedback_policy == "structured":
                feedback[f"first_{side}_failure"] = ({key: first[key] for key in (
                    "status", "test_line", "exception",
                ) if key in first} if first["status"] != "passed" else None)
            else:
                feedback[f"first_{side}_detail"] = first.get("detail", "")[-900:]
        if self.symbol_index is not None or self.feedback_policy == "structured":
            hint = REPAIR_HINTS.get(feedback["screening_verdict"])
            if hint:
                feedback["repair_hint"] = hint
        if self.adaptive_writer:
            repair = writer_triage(verification, coverage_visible=self.guided)
            if repair:
                feedback["writer_triage"] = repair
                feedback.pop("repair_hint", None)
        if self.guided:
            holes = coverage_feedback(verification)
            if holes is not None:
                feedback["uncovered_changed_lines"] = holes
        return Feedback(payload=json.dumps(feedback))

    def save_screening(self):
        self.output.joinpath("screening.json").write_text(json.dumps(self.attempts, indent=2))


class SubmitTestTool(ToolDefinition[SubmitTest, Feedback]):
    ends_turn = True

    @classmethod
    def create(cls, conv_state):
        return [cls(description="Save and verify a proposed test on clean base and head containers.",
                    action_type=SubmitTest, observation_type=Feedback, executor=ConversationReviewer())]


class ConversationReviewer(ToolExecutor):
    def __call__(self, action: SubmitTest, conversation) -> Feedback:
        reviewer = conversation.agent._candidate_reviewer
        if reviewer is None:
            raise RuntimeError("Bind a candidate reviewer before running this OpenHands conversation")
        return reviewer(action, conversation)
