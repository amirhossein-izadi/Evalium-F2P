"""Apply provider-specific policy to OpenHands chat payloads."""

from ..model_routes import ANTHROPIC, ENDPOINT, GO, ROUTER


class DispatchLimitError(ValueError):
    """Local policy stopped the request before the model transport."""


def chat_purpose(request):
    names = {tool.get("function", {}).get("name") for tool in request.get("tools") or []}
    if "submit_test" in names:
        return "writer"
    if len(names) == 1 and names <= {"record_review", "record_probe", "record_contract", "record_challenge"}:
        return "reviewer"
    return "other"


def apply_chat_reasoning(request, *, base_url, model, effort, no_provider_reasoning, writer_thinking):
    request.pop("thinking", None)
    request.pop("reasoning_effort", None)
    if base_url in {ENDPOINT, ROUTER} and model.startswith("openai/openai/"):
        # The SDK and LiteLLM strip a transport prefix. Retain the gateway's catalog prefix.
        request["model"] = model
    if base_url == ANTHROPIC and effort:
        request["drop_params"] = False

    deepseek_go = base_url == f"{GO}/openai/v1" and model == "openai/deepseek-v4.1-flash"
    if deepseek_go and (effort == "none" or writer_thinking == "disabled"):
        request["extra_body"] = {**(request.get("extra_body") or {}), "thinking": {"type": "disabled"}}
    elif effort and (base_url == ROUTER or base_url == ENDPOINT and no_provider_reasoning):
        body = {**(request.get("extra_body") or {}), "reasoning": {"effort": effort}}
        if base_url == ROUTER:
            body["provider"] = {**body.get("provider", {}), "require_parameters": True}
        request["extra_body"] = body
    elif effort:
        # LiteLLM translates this to native Anthropic parameters on the selected route.
        request["reasoning_effort"] = effort


def restrict_chat_tools(request, *, base_url, model, submit_only, single_tool_choice=None):
    if submit_only:
        allowed = [tool for tool in request.get("tools") or [] if tool["function"]["name"] == "submit_test"]
        if len(allowed) != 1:
            raise DispatchLimitError("submission_tool_missing")
        request.update(tools=allowed, tool_choice={"type": "function", "function": {"name": "submit_test"}})
    claude = base_url == ANTHROPIC or base_url == ROUTER and model.startswith("openai/anthropic/")
    if (claude or single_tool_choice == "auto") and isinstance(request.get("tool_choice"), dict):
        # Thinking Claude models require auto. Expose only the requested tool.
        target = request["tool_choice"].get("function", {}).get("name")
        if target:
            request["tools"] = [tool for tool in request["tools"] if tool["function"]["name"] == target]
            if len(request["tools"]) != 1:
                raise DispatchLimitError("named_tool_missing")
            request["tool_choice"] = "auto"


def chat_telemetry(request, purpose):
    body = request.get("extra_body") or {}
    return {
        "purpose": purpose,
        "tool_choice": "named" if isinstance(request.get("tool_choice"), dict) else request.get("tool_choice"),
        "thinking": (body.get("thinking") or {}).get("type", "default"),
        "reasoning_effort": (body.get("reasoning") or {}).get("effort", request.get("reasoning_effort")),
        "finish_reason": None,
        "returned_tools": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }
