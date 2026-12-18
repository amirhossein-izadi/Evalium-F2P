"""One continuous OpenHands history with a checked exploration-to-writing boundary."""

import re
from pathlib import Path
from typing import Annotated

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.event import ActionEvent
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.tool import ToolExecutor
from pydantic import BaseModel, Field, StringConstraints

from .interventions import investigation_limit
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


class Challenge(BaseModel):
    partial_fix: Text = Field(description="Plausible incomplete behavior that passes the primary example")
    contrast: Text = Field(description="Small input change or independent observable that exposes the gap")
    basis: Text = Field(description="Issue statement or existing public contract supporting this expectation")
    check: Text = Field(description="Weakest assertion that rejects this incomplete fix")


class CounterexamplePlan(ReadyToWriteTest):
    challenge: Challenge | None = Field(default=None, description="One evidence-backed contrast, or null when unsupported")


def plan_fields(action, counterexample):
    cls = CounterexamplePlan if counterexample else ReadyToWriteTest
    keys = set(ReadyToWriteTest.__annotations__)
    if counterexample:
        keys.add("challenge")
    return cls(**{key: action[key] for key in keys if key in action}).model_dump(mode="json", include=keys)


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
        raw = plan_fields(action.model_dump(mode="json"), isinstance(action, CounterexamplePlan))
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
    def create(cls, conv_state, base, allowed, counterexample=False):
        return [cls(description="Finish investigation with a plan grounded in the public issue and base evidence.",
                    action_type=CounterexamplePlan if counterexample else ReadyToWriteTest,
                    observation_type=Feedback, executor=RecordPlan(base, allowed))]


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


def lookup_available(flags, status, before, calls):
    """One optional read, only from surplus investigation calls."""
    return "post_plan_lookup" in flags and status == "ready" and before + 3 <= calls


def writing_instruction(status, flags=(), decision=None, plan=None, *, lookup=False):
    from .prompts.rendering import handoff_message
    key = "write_fallback" if status == "fallback" else "write_from_plan"
    text = handoff_message(key)
    if "post_plan_lookup" in flags:
        lookup_key = "check_plan" if "reserve_plan_lookup" in flags else "lookup_once"
        text += handoff_message(lookup_key if lookup else "submit_now")
    if "negative_contract" in flags:
        text += handoff_message("negative_contract")
    # This policy depends only on public evidence, even after a rejected plan.
    if "contract_pair" in flags:
        text += "\n" + handoff_message("contract_pair")
        if "scoped_oracle" in flags:
            text += "\n" + handoff_message("scoped_oracle")
    if status == "ready":
        # Use a fixed order so the combined arm is exactly the two single treatments.
        for factor in ("input_partition", "oracle_selection", "primary_case_first"):
            if factor in flags:
                text += "\n" + handoff_message(factor)
    if status == "ready" and "oracle_design" in flags:
        text += "\n" + handoff_message("oracle_design")
    if status == "ready" and "counterexample_plan" in flags:
        text += handoff_message("apply_challenge")
    if status == "ready" and "branch_counterexample" in flags and decision["enabled"]:
        focus = decision["focus"]
        cue = "an input boundary or alternative outcome"
        if focus and focus["path"] == plan["location"]:
            cue = f"{focus['kind']} around new line {focus['line']}"
        text += handoff_message("output_check", cue=cue)
    if status == "ready" and "contrast_assertions" in flags:
        cue = decision["contrasts"].get(plan["location"])
        if cue:
            return text + handoff_message("contrast_check", line=cue["line"],
                                          axis=handoff_message("axis_" + cue["axis"]))
    if status == "ready" and {"distinguishing_input", "contrast_assertions"}.intersection(flags):
        focus = decision["focus"]
        # Require structural evidence in the *planned* production file.
        if focus and focus["path"] == plan["location"]:
            from .output_routes import input_strategy

            text += handoff_message("input_check", strategy=handoff_message(input_strategy(focus, plan)))
    return text


def investigate(conversation, sandbox, usage, output, flags):
    from ..artifacts import write_json
    from .prompts.rendering import draft_usage_guidance, handoff_message as render
    from .runtime import run_turn

    model = conversation.agent.llm
    limit = investigation_limit(model._call_limit, flags)
    model._handoff_limit = limit
    transition = "phase_only" in flags
    boundary = TRANSITION if transition else HANDOFF
    from ..patch_coordinates import source_patch

    patch = source_patch(sandbox.case)
    decision = None
    if "adaptive_counterexample" in flags:
        from .counterexamples import route

        decision = route(patch)
        if decision["enabled"]:
            flags = [*flags, "counterexample_plan"]
    elif "contrast_assertions" in flags:
        from .contrast_inputs import contrast_route

        decision = contrast_route(patch)
    elif {"branch_counterexample", "distinguishing_input"}.intersection(flags):
        from .output_routes import output_route

        decision = output_route(patch)
    prompt = render("investigate", issue=sandbox.case.instance.issue, patch=patch,
                    calls=limit, boundary=boundary)
    if "contrast_assertions" in flags:
        prompt += render("plan_check")
    if "counterexample_plan" in flags:
        prompt += render("challenge")
    if "reserve_plan_lookup" in flags and limit < model._call_limit - 2:
        prompt += render("reserve")
    if model._stable_tools:
        prompt += render("window", boundary=boundary)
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
        elif not transition and "post_plan_lookup" in flags and len(model._dispatches) == limit:
            # A disallowed batch was rejected before SDK execution. Never
            # promote its contents to a plan, or recover a transport error.
            events = conversation.state.events
            if (events and isinstance(events[-1], ConversationErrorEvent)
                    and events[-1].detail == "inactive_phase_tool"):
                status = "fallback"
        record = {"status": status,
                  "conversation": conversation.id.hex, "dispatches": len(model._dispatches),
                  "limit": limit, "plan": model._validated_plan}
        if decision is not None:
            record["counterexample_route"] = decision
        write_json(output / "handoff.json", record)
    if status == "no_valid_plan":
        return False
    return submit_from_plan(conversation, status, flags, decision, limit)


def submit_from_plan(conversation, status, flags, decision, limit):
    """Write from the completed investigation without repeating discovery."""
    from .prompts.rendering import handoff_message as render
    from .runtime import run_turn

    model = conversation.agent.llm
    open_tools = "open_writing" in flags
    used = len(model._dispatches)
    lookup = lookup_available(flags, status, used, model._call_limit)
    model._submit_only = not (open_tools or lookup) or status == "fallback"
    if not model._submit_only:
        model._draft_lookup_calls = used + 1 if lookup else limit
    conversation.send_message(writing_instruction(status, flags, decision, model._validated_plan, lookup=lookup))
    start = len(conversation.state.events)
    model._post_plan_lookup = lookup
    try:
        ok = run_turn(conversation)
    finally:
        model._post_plan_lookup = False
    if not ok and model._stable_tools and (model._submit_only or lookup):
        events = conversation.state.events[start:]
        actions = [e.tool_name for e in events if isinstance(e, ActionEvent)]
        # Retry one rejected batch only, possibly after a completed lookup.
        # An executed submission or a provider failure is never replayed.
        if (events and isinstance(events[-1], ConversationErrorEvent)
                and events[-1].detail == "inactive_phase_tool"
                and (not actions or (lookup and len(actions) == 1 and actions[0] in LOOKUPS))
                and used + len(actions) + 1 == len(model._dispatches) < model._call_limit):
            model._stable_tools = False
            model._submit_only = True
            conversation.send_message(render("retry_submit"))
            run_turn(conversation)
    return True
