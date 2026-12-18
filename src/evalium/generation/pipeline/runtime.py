"""Construct OpenHands sessions and record stage-local SDK outcomes."""

import json
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from openhands.sdk import AgentContext, Conversation
from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.llm.exceptions import LLMServiceUnavailableError, LLMTimeoutError
from openhands.sdk.event import ActionEvent, AgentErrorEvent, Condensation
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.tool import Tool, register_tool

from ...models.model_routes import ANTHROPIC
from ...models.provider import (
    ITERATIONS_PER_TURN,
    Provider,
)
from ...artifacts import write_json
from ...execution.sandbox import Sandbox
from ...models.compaction import StageCondenser
from .diagnostics import error_citation
from .handoff import FinishInvestigationTool, ReadyToWriteTestTool
from ...models.model import BudgetedAgent, BudgetedLLM, DispatchLimitError
from ..prompts import PromptProfile, prompt_manifest, render, testing_guidance
from ..tools.base_examples import FindBaseExamplesTool
from ..tools.entry_points import FindEntryPointsTool
from ..tools.issue import ReadIssueTool
from ..tools.routed_examples import RouteEvidenceTool
from ..tools.source import ReadSourceTool
from ..prompts.rendering import check_test_guidance, writer_policy_guidance
from ..tools.submission import CheckTestTool, SubmitTestTool

register_tool(ReadyToWriteTestTool.name, ReadyToWriteTestTool)
register_tool(FinishInvestigationTool.name, FinishInvestigationTool)
register_tool(RouteEvidenceTool.name, RouteEvidenceTool)
register_tool(ReadSourceTool.name, ReadSourceTool)
register_tool(FindEntryPointsTool.name, FindEntryPointsTool)
register_tool(ReadIssueTool.name, ReadIssueTool)
register_tool(SubmitTestTool.name, SubmitTestTool)
register_tool(CheckTestTool.name, CheckTestTool)
register_tool(FindBaseExamplesTool.name, FindBaseExamplesTool)


def source_context(allowed, profile: PromptProfile = "testing", *, check_test=False, study_manifest=None):
    """Keep the first context hint bounded even when the production diff is large."""
    paths = sorted(set(allowed))
    listed = []
    remaining = 2000
    for path in paths:
        name = json.dumps(path, ensure_ascii=False)
        if len(name) + 2 > remaining:
            break
        listed.append(name)
        remaining -= len(name) + 2
    index = "[" + ", ".join(listed) + "]"
    parts = [render("context", listed=len(listed), total=len(paths), paths=index)]
    if len(listed) < len(paths):
        parts.append(render("more_paths"))
    if profile == "testing":
        parts.append(testing_guidance())
    if check_test:
        parts.append(check_test_guidance())
    parts.extend(writer_policy_guidance(study_manifest))
    return AgentContext(system_message_suffix="\n\n".join(parts))


def create_model(provider: Provider):
    return BudgetedLLM(
        usage_id="evalium",
        model=("anthropic/" if provider.endpoint == ANTHROPIC else "openai/") + provider.wire_model,
        reasoning_effort=provider.effort,
        capability_overrides=({"supports_reasoning_effort": True}
                              if provider.effort or provider.supports_low_effort else {}),
        api_mode=provider.api_mode,
        base_url=provider.endpoint,
        api_key=provider.key,
        evalium_catalog_id=provider.model,
        compact_at_percent=provider.compact_at_percent,
        evalium_input_cap=provider.input_cap,
        evalium_output_cap=provider.output_cap,
        evalium_structured_responses=provider.input_estimator == "responses",
        evalium_writer_thinking=provider.writer_thinking,
        evalium_single_tool_choice=provider.single_tool_choice,
        input_rate=provider.token_rate("prompt"),
        output_rate=provider.token_rate("completion"),
        request_fee=provider.token_rate("request") or 0,
        max_input_tokens=provider.input_cap or provider.catalog_input,
        max_output_tokens=provider.output_cap or provider.catalog_output,
        timeout=provider.request_timeout_seconds,
        num_retries=1,
        native_tool_calling=True,
    )


def create_conversation(
    sandbox: Sandbox,
    provider: Provider,
    output: Path,
    reviewer,
    *,
    base_examples=True,
    evidence_router=None,
    prompt_profile: PromptProfile = "testing",
    study_manifest=None,
    iterations_per_turn=ITERATIONS_PER_TURN,
    grounded_tools=False,
    class_summaries=False,
    check_test=False,
):
    llm = create_model(provider)
    base = str(sandbox.case.base.resolve()) if base_examples else None
    tool_context = {"base": base, "preferred": sorted(sandbox.changed)} if grounded_tools else {}
    reader = Tool(
        name=ReadSourceTool.name,
        params={
            "root": str(sandbox.case.head.resolve()),
            "allowed": list(sandbox.case.instance.context),
            **tool_context,
            **({"class_summaries": True} if class_summaries else {}),
        },
    )
    tools = [reader, Tool(name=SubmitTestTool.name)]
    task = sandbox.case.instance
    if (study_manifest or {}).get("phase_only"):
        tools.append(Tool(name=FinishInvestigationTool.name))
    elif (study_manifest or {}).get("handoff_sha256"):
        from ..design.counterexamples import route

        adaptive = study_manifest.get("adaptive_counterexample")
        tools.append(Tool(name=ReadyToWriteTestTool.name, params={
            "base": base, "allowed": sorted(set(task.context) | set(sandbox.changed)),
            "counterexample": route(sandbox.case.patch)["enabled"] if adaptive else study_manifest["counterexample_plan"],
        }))
    issue_full = getattr(task, "issue_full", "")
    if issue_full and issue_full != task.issue:
        tools.append(Tool(name=ReadIssueTool.name, params={"issue": issue_full}))
    if check_test:
        tools.append(Tool(name=CheckTestTool.name))
    if base_examples:
        tools.append(Tool(name=FindBaseExamplesTool.name, params={"base": base, **tool_context}))
    if grounded_tools:
        if not base_examples:
            raise ValueError("Grounded tools require base examples")
        tools.append(Tool(name=FindEntryPointsTool.name, params=tool_context))
    if evidence_router:
        if not base_examples:
            raise ValueError("Evidence routing requires base examples")
        tools.append(Tool(name=RouteEvidenceTool.name, params={"base": str(sandbox.case.base.resolve()), "model": evidence_router}))
    agent = BudgetedAgent(
        llm=llm,
        condenser=StageCondenser(),
        tools=tools,
        include_default_tools=["FinishTool"],
        agent_context=source_context(reader.params["allowed"], prompt_profile, check_test=check_test,
                                     study_manifest=study_manifest),
    )
    workspace = output / "workspace"
    workspace.mkdir()
    write_json(output / "prompt-manifest.json", study_manifest or prompt_manifest(prompt_profile))
    conversation = Conversation(
        agent=agent,
        workspace=workspace,
        persistence_dir=output / "trajectory",
        max_iteration_per_run=iterations_per_turn,
    )
    conversation.agent._candidate_reviewer = reviewer
    return conversation


def run_turn(conversation):
    """Keep earlier submissions usable if the local budget stops this turn."""
    state = conversation.state
    start = len(state.events)
    began = time.monotonic()
    timed_out = False
    try:
        conversation.run()
    except (LLMTimeoutError, ConversationRunError) as exc:
        cause = exc.original_exception if isinstance(exc, ConversationRunError) else exc
        timed_out = isinstance(cause, LLMTimeoutError)
        if not isinstance(cause, DispatchLimitError):
            raise
        return False
    finally:
        events = state.events[start:]
        actions = Counter(event.tool_name for event in events if isinstance(event, ActionEvent))
        failures = Counter(
            event.classification.kind.value if event.classification else "unknown"
            for event in events
            if isinstance(event, (AgentErrorEvent, ConversationErrorEvent))
        )
        last_error = next((event for event in reversed(events) if isinstance(event, ConversationErrorEvent)), None)
        conversation.agent._sdk_turns.append(
            {
                "conversation_id": conversation.id.hex,
                "start_event_index": start,
                "event_count": len(events),
                "compactions": sum(isinstance(event, Condensation) for event in events),
                "execution_status": state.execution_status.value,
                "tool_actions": dict(actions),
                "failure_kinds": dict(failures),
                "wall_seconds": round(time.monotonic() - began, 3),
                **({"model_timeout": True} if timed_out else {}),
                **({"last_conversation_error": error_citation(last_error.model_dump(mode="json"))}
                   if last_error is not None else {}),
                "iteration_limit_reached": any(
                    isinstance(e, ConversationErrorEvent) and e.code == "MaxIterationsReached"
                    for e in events
                ),
            }
        )
    return True


@contextmanager
def isolated_stage(stage):
    """Only an accounted provider outage may be isolated from sibling forks."""
    try:
        yield
    except (LLMTimeoutError, LLMServiceUnavailableError, ConversationRunError) as exc:
        cause = exc.original_exception if isinstance(exc, ConversationRunError) else exc
        if isinstance(cause, LLMTimeoutError):
            status = "model_timeout"
        elif isinstance(cause, LLMServiceUnavailableError):
            status = "provider_unavailable"
        else:
            raise
        usage = json.loads((stage / "usage.json").read_bytes())
        write_json(stage / "arm-error.json", {"arm": stage.name, "status": status,
                                              "dispatch_count": usage["dispatch_count"]})


def investigation_prefix(conversation):
    """Snapshot only the history and the registered tools, never SDK credentials."""
    from ...artifacts import sha

    def digest(items):
        data = [item.model_dump(mode="json", exclude_none=True) for item in items]
        return sha(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())

    return {"history_sha256": digest(conversation.state.events), "tools_sha256": digest(conversation.agent.tools)}


@contextmanager
def fork_writer(source, prefix, reviewer, plan):
    """Bind private SDK state once and refuse a fork with inherited usage or changed history."""
    from contextlib import closing
    from copy import deepcopy

    with closing(source.fork(reset_metrics=True)) as branch:
        model = branch.agent.llm
        if (investigation_prefix(branch) != prefix or model._dispatches or branch.agent._sdk_turns
                or model.metrics.token_usages):
            raise RuntimeError("Design fork did not preserve the investigation or reset accounting")
        branch.agent._candidate_reviewer = reviewer
        model._validated_plan = deepcopy(plan)
        yield branch


def run_investigation(source, sandbox, provider, directory, plan, usage_context):
    from ...models.usage import save_usage
    from .handoff import investigate_plan
    from .submission import configure_writer

    model = source.agent.llm
    configure_writer(model, plan.flags, no_provider_reasoning=False, limit=plan.limit)
    model._stable_tools = True
    try:
        record, effective = investigate_plan(source, sandbox, usage_context, directory, plan.flags)
        if effective != plan.flags or source.agent._candidate_reviewer.attempts:
            raise RuntimeError("The investigation must be independent of writing and screening")
        return record
    finally:
        save_usage(source, provider, directory)
