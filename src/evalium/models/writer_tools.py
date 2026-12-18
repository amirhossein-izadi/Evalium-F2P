"""Separate advertised tools from allowed actions and validate a writer batch."""
from .request_policy import DispatchLimitError


def validate_writer_response(model, result, tools):
    if model._stable_tools:
        # The catalog is a declaration, never permission. Check the entire
        # batch before returning a single action to the SDK for execution.
        active = {t.name for t in tools}
        calls = result.message.tool_calls or ()
        if (any(c.name not in active for c in calls)
                or (model._post_plan_lookup and len(calls) > 1
                    and any(c.name != "submit_test" for c in calls))):
            raise DispatchLimitError("inactive_phase_tool")
    if model._submit_only and (model._validated_plan is not None or model._rejected_plan_at is not None):
        if any(call.name != "submit_test" for call in result.message.tool_calls or ()):
            raise DispatchLimitError("invalid_writing_tool")
    if model._handoff_limit is not None:
        calls = result.message.tool_calls or []
        allowed = {t.name for t in tools}
        if (any(c.name not in allowed for c in calls)
                or len(calls) > 1 and any(c.name in {"ready_to_write_test", "finish_investigation"} for c in calls)):
            raise DispatchLimitError("invalid_investigation_tool_batch")
        return result
    if model.evalium_recover_submissions and any(t.name == "submit_test" for t in tools or ()):
        from ..generation.submission.submission_recovery import limit_submissions, recover_single_description, recover_submission

        message, record = recover_submission(result.message)
        if record is None:
            message, record = recover_single_description(message)
        if model.evalium_single_submission and record is None:
            message, record = limit_submissions(message)
        if record is not None:
            model._submission_recoveries.append({"dispatch": len(model._dispatches), **record})
            return result.model_copy(update={"message": message})
    return result


def writer_tool_views(model, messages, tools):
    from ..generation.pipeline.handoff import BOUNDARIES, LOOKUPS, phase_tools

    active = phase_tools(tools, model)
    if not model._stable_tools:
        return messages, active, active
    visible = LOOKUPS | BOUNDARIES | {"submit_test"}
    catalog = [t for t in tools or () if t.name in visible]
    names = {t.name for t in catalog}
    if len(names & BOUNDARIES) != 1 or "submit_test" not in names:
        raise DispatchLimitError("invalid_phase_catalog")
    if model._requires_submission():
        active = [t for t in active if t.name == "submit_test"]
    last_plan = model._handoff_limit is not None and len(model._dispatches) + 1 == model._handoff_limit
    if last_plan or (model._post_plan_lookup and model._requires_submission()):
        from openhands.sdk.llm.message import Message, TextContent
        from ..generation.prompts.rendering import handoff_message

        text = handoff_message("retry_plan" if last_plan else "submit_now",
                               boundary=next(iter(names & BOUNDARIES)))
        messages = [*messages, Message(role="user", content=[TextContent(text=text)])]
    return messages, catalog, active
