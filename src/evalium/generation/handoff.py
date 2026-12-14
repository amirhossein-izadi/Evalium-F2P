"""One continuous OpenHands history with a checked exploration-to-writing boundary."""

import re
from pathlib import Path
from typing import Annotated

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, StringConstraints

from .tools.base_examples import BaseExamples, corpus_for
from .tools.feedback import Feedback

HANDOFF = "ready_to_write_test"
TRANSITION = "finish_investigation"
BOUNDARIES = {HANDOFF, TRANSITION}
LOOKUPS = frozenset({"read_source", "read_issue", "find_base_examples", "find_entry_points", "route_evidence"})
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]


class ReadyToWriteTest(Action):
    location: Text = Field(description="Exact repository-relative path to a relevant production file")
    cause: Text = Field(description="Affected symbol and likely cause, with uncertainty if needed")
    behavior: Text = Field(description="Old behavior versus the required public outcome, citing the issue")
    trigger: Text = Field(description="Public entry point, input and setup needed to reach the behavior")
    references: list[Text] = Field(max_length=5, description="Exact base test file paths consulted, [] if none")
    assertions: Text = Field(description="Distinguishing check and permitted alternative outcomes")


def canonical_plan(fields):
    """Strip a symbol annotation only. The caller must still verify both path sets."""
    path, sep, suffix = fields["location"].partition(":")
    if sep and not re.fullmatch(r"(?:[A-Za-z_]\w*(?:\.\w+)*|[1-9]\d*)(?: \(called by [\w.]+\))?", suffix):
        raise ValueError("Invalid production path annotation")
    if (not path or path.startswith("/") or "\\" in path
            or any(not part or part.startswith(".") for part in path.split("/"))):
        raise ValueError("Invalid production path")
    if ":" in fields["location"] and not path.endswith(".py"):
        raise ValueError("Only Python symbols can qualify a production path")
    # Only a duplicate of the exact production path may be discarded.
    return {**fields, "location": path, "references": [r for r in fields["references"] if r != path]}


class FinishInvestigation(Action):
    """End the lookup phase without asking for a structured plan."""


class RecordTransition(ToolExecutor):
    def __call__(self, action, conversation):
        model = conversation.agent.llm
        if model._handoff_limit is None or model._validated_plan is not None:
            return Feedback(is_error=True, payload="Investigation is closed.")
        model._validated_plan = {}
        return Feedback(payload="Investigation complete. Write the test now.")


class FinishInvestigationTool(ToolDefinition[FinishInvestigation, Feedback]):
    ends_turn = True

    @classmethod
    def create(cls, conv_state):
        return [cls(description="End investigation and start writing the test.",
                    action_type=FinishInvestigation, observation_type=Feedback, executor=RecordTransition())]


class RecordPlan(ToolExecutor):
    def __init__(self, base, allowed):
        self.base = base
        self.allowed = frozenset(name for name in allowed if corpus_for(Path(name)) is None)

    def __call__(self, action, conversation):
        model = conversation.agent.llm
        if model._handoff_limit is None or model._validated_plan is not None:
            return Feedback(is_error=True, payload="Investigation is closed.")
        raw = action.model_dump(mode="json", include=set(ReadyToWriteTest.__annotations__))
        model._rejected_plan_at = len(model._dispatches)
        try:
            plan = canonical_plan(raw)
        except ValueError:
            plan = None
        if not plan or plan["location"] not in self.allowed:
            return Feedback(is_error=True, payload="Use an exact allowed production path from the issue context or diff.")
        if plan["references"] and self.base is None:
            return Feedback(is_error=True, payload="No base examples available. Use [] for references.")
        if plan["references"]:
            tests = BaseExamples(self.base).files["tests"]
            if any(path not in tests for path in plan["references"]):
                return Feedback(is_error=True, payload="Use only paths of consulted base tests, or [] if none.")
        model._validated_plan = plan
        if raw != plan:
            return Feedback(payload="Normalized exact path and references. Use the issue as the oracle. "
                            + str((plan["location"], plan["references"])))
        return Feedback(payload="Paths checked. The planned behavior is a hypothesis. Write the test now.")


class ReadyToWriteTestTool(ToolDefinition[ReadyToWriteTest, Feedback]):
    ends_turn = True

    @classmethod
    def create(cls, conv_state, base, allowed):
        return [cls(description="Finish investigation with a plan grounded in the public issue and base evidence.",
                    action_type=ReadyToWriteTest, observation_type=Feedback, executor=RecordPlan(base, allowed))]


def phase_tools(tools, model):
    """Filter SDK definitions before either Chat or Responses serializes them."""
    if not tools or not any(t.name in BOUNDARIES for t in tools):
        return tools
    if model._handoff_limit is None:
        if model._submit_only:
            return [t for t in tools if t.name == "submit_test"]
        if model._validated_plan is not None and model._draft_lookup_calls is not None:
            return [t for t in tools if t.name in LOOKUPS or t.name == "submit_test"]
        return [t for t in tools if t.name not in BOUNDARIES]
    last = len(model._dispatches) + 1 >= model._handoff_limit
    if len(model._dispatches) >= model._handoff_limit:
        from .request_policy import DispatchLimitError

        raise DispatchLimitError("investigation_limit")
    return [t for t in tools if t.name in BOUNDARIES or (not last and t.name in LOOKUPS)]


def writing_instruction(status):
    from .prompts.rendering import handoff_message
    key = "write_fallback" if status == "fallback" else "write_from_plan"
    return handoff_message(key)


def investigate(conversation, sandbox, usage, output, flags):
    from ..artifacts import write_json
    from .prompts.rendering import draft_usage_guidance, handoff_message as render
    from .runtime import run_turn

    model = conversation.agent.llm
    limit = model._call_limit - 2  # Preserve one submission and one repair opportunity.
    model._handoff_limit = limit
    transition = "phase_only" in flags
    open_tools = "open_writing" in flags
    boundary = TRANSITION if transition else HANDOFF
    prompt = render("investigate", issue=sandbox.case.instance.issue, patch=sandbox.case.patch,
                    calls=limit, boundary=boundary)
    if usage is not None:
        prompt += "\n" + draft_usage_guidance(usage)
    try:
        while len(model._dispatches) < limit and model._validated_plan is None:
            before = len(model._dispatches)
            conversation.send_message(prompt)
            if not run_turn(conversation) or len(model._dispatches) == before:
                break
            prompt = render("retry_plan", boundary=boundary)
    finally:
        model._handoff_limit = None
        status = "no_valid_plan"
        if model._validated_plan is not None:
            status = "transition" if transition else "ready"
        elif not transition and model._rejected_plan_at == len(model._dispatches) == limit:
            status = "fallback"
        record = {"status": status,
                  "conversation": conversation.id.hex, "dispatches": len(model._dispatches),
                  "limit": limit, "plan": model._validated_plan}
        write_json(output / "handoff.json", record)
    if status == "no_valid_plan":
        return False
    model._submit_only = not open_tools or status == "fallback"
    if not model._submit_only:
        model._draft_lookup_calls = limit
    conversation.send_message(writing_instruction(status))
    run_turn(conversation)
    return True
