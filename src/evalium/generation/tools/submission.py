import json
from pathlib import Path

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field

from ...artifacts import sha, write_json
from ...scoring.evaluation import preview_verdict, screening_verdict
from ...observability import span
from ...execution.sandbox import Sandbox
from ..candidates.selection import coverage_feedback
from ..revision.triage import writer_triage
from .feedback import Feedback


REPAIR_HINTS = {
    "infrastructure_failure": "Keep the oracle unchanged. Diagnose the execution environment.",
    "invalid_candidate": "Resolve syntax, imports, or test discovery on head before changing the assertion.",
    "inconsistent_replays": "Make the inputs and setup deterministic before changing the oracle.",
    "fails_on_fixed_revision": "Repair setup first. Derive the expected behavior from the issue.",
    "passes_on_both": "Preserve the working setup and choose an input that distinguishes the issue behavior.",
    "unattributed_failure": "Make the base failure come from the intended behavioral check.",
}


class CheckTest(Action):
    source: str = Field(min_length=1, max_length=10000, description="Complete Python file defining one unittest test method")


class SubmitTest(CheckTest):
    behavior: str = Field(min_length=10, max_length=1500, description="Setup, expected public behavior, and why the issue requires it")


class CandidateReviewer(ToolExecutor):
    def __init__(self, sandbox: Sandbox, output: Path, guided: bool, *,
                 feedback_policy=None, grounded_tools=False, adaptive_writer=False, api_diagnostics=False):
        self.sandbox = sandbox
        self.output = output
        self.guided = guided
        self.feedback_policy = feedback_policy
        self.adaptive_writer = adaptive_writer
        self.api_diagnostics = api_diagnostics
        self.symbol_index = None
        if grounded_tools:
            from .symbols import SymbolIndex

            self.symbol_index = SymbolIndex(sandbox.case.base, sandbox.case.head,
                                            sandbox.case.instance.context, sandbox.changed)
        self.attempts = []
        self.previews = []
        self.preview_cache = {}
        self.scenario_anchor = None
        self.limit = 2
        self.deduplicate = False
        self.last_duplicate = None
        self.public_only = False
        self.reject_trivial = False
        self.last_trivial = None

    def _private_feedback(self, source):
        if self.public_only:
            from ..submission.public_surface import public_surface

            evidence = public_surface(source)
            if evidence["status"] == "private_access":
                return Feedback(payload=json.dumps({
                    "screened": False, "public_surface": evidence,
                    "repair": "Keep the same issue scenario. Use public calls and observe a return value, "
                              "documented exception or caller-owned object. Do not rename or hide private access.",
                }))
        return None

    @span("tool.submit_test")
    def __call__(self, action: SubmitTest, conversation=None) -> Feedback:
        self.last_duplicate = None
        self.last_trivial = None
        if len(self.attempts) >= self.limit:
            return Feedback(payload="The candidate submission limit has been reached.")
        if rejected := self._private_feedback(action.source):
            return rejected
        candidate = action.source.encode()
        if self.scenario_anchor is not None:
            from ..revision.scenario import extend_scenario

            try:
                candidate = extend_scenario(self.scenario_anchor, candidate)
            except (ValueError, SyntaxError, RecursionError):
                return Feedback(payload=json.dumps({
                    "screened": False,
                    "repair": "Use a distinct, compact unittest.TestCase with imports, one plain test and an assertion.",
                }))
        if self.reject_trivial:
            from ..repair.repair_progress import trivial_submission

            if trivial_submission(action.source):
                self.last_trivial = sha(candidate)
                return Feedback(payload=json.dumps({
                    "screened": False, "trivial": self.last_trivial,
                    "repair": "No project behavior. Repair the last substantive test, keeping its issue assertion.",
                }))
        if self.deduplicate:
            digest = sha(candidate)
            for previous in self.attempts:
                if previous["sha256"] == digest and (self.output / previous["artifact"]).read_bytes() == candidate:
                    self.last_duplicate = digest
                    return Feedback(payload=json.dumps({"duplicate_of": previous["artifact"],
                                                        "sha256": digest, "screened_again": False}))
        artifact = f"candidate-{len(self.attempts) + 1}.py"
        (self.output / artifact).write_bytes(candidate)
        verification = self.sandbox.verify(candidate, repeats=2)
        row = {
            "artifact": artifact, "sha256": sha(candidate),
            "behavior": action.behavior, **verification,
        }
        if self.scenario_anchor is not None:
            row["scenario_extension"] = {"draft_sha256": sha(self.scenario_anchor),
                                         "submission_sha256": sha(action.source.encode())}
        self.attempts.append(row)
        self.save_screening()
        feedback = self.feedback(verification)
        if (self.adaptive_writer and self.symbol_index is not None
                and any(o.get("exception") == "TypeError" for o in row["observations"])):
            from ..context.path_contract import base_path_type
            from ..repair.repair_progress import progress_note

            site = progress_note([row], row, stage=self.output).get("repair_site")
            if site and site["kind"] == "path_coercion":
                annotation = base_path_type(self.symbol_index, row, site)
                if annotation:
                    feedback["path_contract"] = annotation
        return Feedback(payload=json.dumps(feedback))

    @span("tool.check_test")
    def preview(self, source):
        candidate = source.encode()
        digest = sha(candidate)
        if digest in self.preview_cache:
            return Feedback(payload=json.dumps(self.preview_cache[digest]))
        observed = self.sandbox.verify(candidate, repeats=1)
        evidence = self.feedback(observed, preview=True)
        payload = {"preview": True, "sha256": digest, **evidence}
        self.previews.append({"sha256": digest, "observations": observed["observations"], "feedback": payload})
        write_json(self.output / "previews.json", self.previews)
        if evidence["screening_verdict"] != "infrastructure_failure":
            self.preview_cache[digest] = payload
        return Feedback(payload=json.dumps(payload))

    def feedback(self, verification, *, preview=False):
        observations = verification["observations"]
        feedback = {
            "behavioral_candidate": verification["behavioral_candidate"],
            "screening_verdict": preview_verdict(verification) if preview else screening_verdict(verification),
            "base_failure_kind": verification.get("failure_kind"),
            "base": [r["status"] for r in observations if r["revision"] == "base"],
            "head": [r["status"] for r in observations if r["revision"] == "head"],
        }
        for side in ("base", "head"):
            first = next(ob for ob in observations if ob["revision"] == side)
            if self.symbol_index is not None:
                from .diagnostics import diagnostic

                feedback[f"first_{side}_failure"] = diagnostic(first, self.symbol_index)
            elif preview or self.feedback_policy == "structured":
                feedback[f"first_{side}_failure"] = ({key: first[key] for key in (
                    "status", "test_line", "exception",
                ) if key in first} if first["status"] != "passed" else None)
            else:
                detail = first.get("detail", "")
                key = f"first_{side}_detail"
                feedback[key] = detail[-900:]
                if len(detail) > 900:
                    feedback[f"{key}_omitted_chars"] = len(detail) - 900
        if preview or self.symbol_index is not None or self.feedback_policy == "structured":
            hint = REPAIR_HINTS.get(feedback["screening_verdict"])
            if hint:
                feedback["repair_hint"] = hint
        if self.adaptive_writer and not preview:
            repair = writer_triage(verification, coverage_visible=self.guided)
            if repair:
                feedback["writer_triage"] = repair
                feedback.pop("repair_hint", None)
        if self.guided:
            holes = coverage_feedback(verification)
            if holes is not None:
                feedback["uncovered_changed_lines"] = holes
        if self.api_diagnostics and (api_evidence := verification.get("api_failure_evidence")):
            feedback["api_failure_evidence"] = api_evidence
        if preview:
            feedback.pop("behavioral_candidate")
        return feedback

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


class CheckTestTool(ToolDefinition[CheckTest, Feedback]):
    @classmethod
    def create(cls, conv_state):
        return [cls(description="Run one provisional base/head check without selecting or submitting the test.",
                    action_type=CheckTest, observation_type=Feedback, executor=ConversationPreview())]


class ConversationPreview(ToolExecutor):
    def __call__(self, action: CheckTest, conversation) -> Feedback:
        reviewer = conversation.agent._candidate_reviewer
        if reviewer is None:
            raise RuntimeError("Bind a candidate reviewer before running this OpenHands conversation")
        return reviewer.preview(action.source)
