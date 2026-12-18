"""Derive token-counting inputs and catalog fingerprints from final requests."""
import json
from hashlib import sha256


def responses_count_inputs(request, *, structured):
    # Unverified items always retain their full serialized cost.
    if not structured:
        payload = {k: request.get(k) for k in ("instructions", "input", "tools", "tool_choice")}
        return [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], None, None

    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig as Responses,
    )

    messages = Responses.transform_responses_api_input_to_messages(request["input"], request)
    tools, _ = Responses.transform_responses_api_tools_to_chat_completion_tools(request.get("tools") or [])
    return messages, tools, request.get("tool_choice")


def catalog_record(request, *, stable_tools):
    # Preserve declaration order. Hash the final SDK request, after filtering.
    schema = json.dumps(request.get("tools") or [], ensure_ascii=False, separators=(",", ":"))
    system = request.get("instructions") or [m.get("content") for m in request.get("messages", [])
                                             if m.get("role") in ("system", "developer")]
    prefix = json.dumps(system, ensure_ascii=False, separators=(",", ":"))
    return {"tools_sha256": sha256(schema.encode()).hexdigest(), "stable_tools": stable_tools,
            "system_sha256": sha256(prefix.encode()).hexdigest()}
