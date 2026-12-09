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
from .feedback import Feedback


class SubmitTest(Action):
    behavior: str = Field(min_length=10, max_length=1500, description="Setup, expected public behavior, and why the issue requires it")
    source: str = Field(min_length=1, max_length=10000, description="Complete Python file defining one unittest test method")


class CandidateReviewer(ToolExecutor):
    def __init__(self, sandbox: Sandbox, output: Path, guided: bool):
        self.sandbox = sandbox
        self.output = output
        self.guided = guided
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
            "first_base_detail": observations[0].get("detail", "")[-900:],
            "first_head_detail": observations[1].get("detail", "")[-900:],
        }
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
