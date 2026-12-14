"""One continuous OpenHands history with a checked exploration-to-writing boundary."""

from pathlib import Path
from typing import Annotated

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, StringConstraints

from .tools.base_examples import BaseExamples, corpus_for
from .tools.feedback import Feedback

HANDOFF = "ready_to_write_test"
LOOKUPS = frozenset({"read_source", "read_issue", "find_base_examples", "find_entry_points", "route_evidence"})
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]


class ReadyToWriteTest(Action):
    location: Text = Field(description="Exact repository-relative path to a relevant production file")
    cause: Text = Field(description="Affected symbol and likely cause, with uncertainty if needed")
    behavior: Text = Field(description="Old behavior versus the required public outcome, citing the issue")
    trigger: Text = Field(description="Public entry point, input and setup needed to reach the behavior")
    references: list[Text] = Field(max_length=5, description="Exact base test file paths consulted, [] if none")
    assertions: Text = Field(description="Distinguishing check and permitted alternative outcomes")


class RecordPlan(ToolExecutor):
    def __init__(self, base, allowed):
        self.base = base
        self.allowed = frozenset(name for name in allowed if corpus_for(Path(name)) is None)

    def __call__(self, action, conversation):
        model = conversation.agent.llm
        if model._handoff_limit is None or model._validated_plan is not None:
            return Feedback(is_error=True, payload="Investigation is closed.")
        if action.location not in self.allowed:
            return Feedback(is_error=True, payload="Use an exact allowed production path from the issue context or diff.")
        if action.references and self.base is None:
            return Feedback(is_error=True, payload="No base examples available. Use [] for references.")
        if action.references:
            tests = BaseExamples(self.base).files["tests"]
            if any(path not in tests for path in action.references):
                return Feedback(is_error=True, payload="Use only paths of consulted base tests, or [] if none.")
        model._validated_plan = action.model_dump(mode="json", include=set(ReadyToWriteTest.__annotations__))
        return Feedback(payload="Paths checked. The planned behavior is a hypothesis. Write the test now.")


class ReadyToWriteTestTool(ToolDefinition[ReadyToWriteTest, Feedback]):
    ends_turn = True

    @classmethod
    def create(cls, conv_state, base, allowed):
        return [cls(description="Finish investigation with a plan grounded in the public issue and base evidence.",
                    action_type=ReadyToWriteTest, observation_type=Feedback, executor=RecordPlan(base, allowed))]


def phase_tools(tools, model):
    """Filter SDK definitions before either Chat or Responses serializes them."""
    if not tools or not any(t.name == HANDOFF for t in tools):
        return tools
    if model._handoff_limit is None:
        if model._submit_only:
            return [t for t in tools if t.name == "submit_test"]
        return [t for t in tools if t.name != HANDOFF]
    last = len(model._dispatches) + 1 >= model._handoff_limit
    if len(model._dispatches) >= model._handoff_limit:
        from .request_policy import DispatchLimitError

        raise DispatchLimitError("investigation_limit")
    return [t for t in tools if t.name == HANDOFF or (not last and t.name in LOOKUPS)]


def investigate(conversation, sandbox, usage, output):
    from ..artifacts import write_json
    from .prompts.rendering import draft_usage_guidance, handoff_message as render
    from .runtime import run_turn

    model = conversation.agent.llm
    limit = model._call_limit - 2  # Preserve one submission and one repair opportunity.
    model._handoff_limit = limit
    prompt = render("investigate", issue=sandbox.case.instance.issue, patch=sandbox.case.patch, calls=limit)
    if usage is not None:
        prompt += "\n" + draft_usage_guidance(usage)
    try:
        while len(model._dispatches) < limit and model._validated_plan is None:
            before = len(model._dispatches)
            conversation.send_message(prompt)
            if not run_turn(conversation) or len(model._dispatches) == before:
                break
            prompt = render("retry_plan")
    finally:
        model._handoff_limit = None
        record = {"status": "ready" if model._validated_plan else "no_valid_plan",
                  "conversation": conversation.id.hex, "dispatches": len(model._dispatches),
                  "limit": limit, "plan": model._validated_plan}
        write_json(output / "handoff.json", record)
    if not model._validated_plan:
        return False
    model._submit_only = True
    conversation.send_message(render("write_from_plan"))
    run_turn(conversation)
    return True
