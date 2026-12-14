"""Record response telemetry and persist per-stage model usage."""

from ..artifacts import write_json
from ..observability.journal import update_active


def record_response_usage(fields, response, input_rate=None, output_rate=None, request_fee=0):
    chat = fields.get("chat_dispatch")
    if chat is not None:
        choices = getattr(response, "choices", None)
        if choices:
            choice = choices[0]
            chat["finish_reason"] = getattr(choice, "finish_reason", None)
            message = getattr(choice, "message", None)
            if message is not None:
                chat["returned_tools"] = [call.function.name for call in (getattr(message, "tool_calls", None) or [])]
    usage = getattr(response, "usage", None)
    # LiteLLM may normalize an empty usage object to zero counters. A chat
    # exchange here always has a prompt. Preserve unavailable measurements.
    if usage is None or not (getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0)):
        return
    prompt = getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None) or getattr(usage, "output_tokens_details", None)
    for key, source, name in (("input_tokens", usage, "prompt_tokens"), ("output_tokens", usage, "completion_tokens"),
                              ("input_tokens", usage, "input_tokens"), ("output_tokens", usage, "output_tokens"),
                              ("cache_read_tokens", prompt, "cached_tokens"),
                              ("cache_write_tokens", usage, "cache_creation_input_tokens"),
                              ("cache_write_tokens", prompt, "cache_write_tokens"),
                              ("reasoning_tokens", completion, "reasoning_tokens")):
        value = getattr(source, name, None)
        if type(value) is int and value >= 0:
            fields[key] = value
    if chat is not None:
        chat["completion_tokens"] = fields.get("output_tokens")
        chat["reasoning_tokens"] = fields.get("reasoning_tokens")
    if input_rate is not None and output_rate is not None and "output_tokens" in fields:
        fields["estimated_input_usd"] = fields["input_tokens"] * input_rate
        fields["estimated_output_usd"] = fields["output_tokens"] * output_rate
        fields["estimated_cost_usd"] = fields["estimated_input_usd"] + fields["estimated_output_usd"] + request_fee

    # Checkpoint the same span, never a second billable row. A hard exit may
    # prevent both the context manager and the stage ledger from closing.
    if fields.get("dispatched"):
        update_active(**fields)


def save_usage(conversation, provider, output):
    save_model_usage(conversation.agent.llm, provider, output, conversation.agent._sdk_turns)


def save_model_usage(llm, provider, output, sdk_turns):
    usage = llm.metrics.token_usages
    totals = {name: sum(getattr(row, name) for row in usage) for name in
              ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")}
    complete = len(usage) == len(llm._dispatches)
    prompt, completion = provider.token_rate("prompt"), provider.token_rate("completion")
    reported_estimate = adjusted = None
    if prompt is not None and completion is not None:
        request_fees = len(usage) * (provider.token_rate("request") or 0)
        reported_estimate = totals["prompt_tokens"] * prompt + totals["completion_tokens"] * completion + request_fees
        read, write = provider.token_rate("input_cache_read"), provider.token_rate("input_cache_write")
        # On this chat endpoint cached tokens are buckets within input, and
        # reasoning tokens a subset of completion. Never bill either twice.
        if (all(row.cache_read_tokens + row.cache_write_tokens <= row.prompt_tokens for row in usage)
                and (not totals["cache_read_tokens"] or read is not None)
                and (not totals["cache_write_tokens"] or write is not None)):
            ordinary = totals["prompt_tokens"] - totals["cache_read_tokens"] - totals["cache_write_tokens"]
            adjusted = (ordinary * prompt + totals["completion_tokens"] * completion
                        + totals["cache_read_tokens"] * (read or 0) + totals["cache_write_tokens"] * (write or 0) + request_fees)
    write_json(output / "usage.json", {
        "model": provider.model, "catalog_pricing": provider.pricing,
        "sdk_turns": sdk_turns, "request_timeout_seconds": provider.request_timeout_seconds,
        **({"submission_recoveries": llm._submission_recoveries}
           if getattr(llm, "evalium_recover_submissions", False) else {}),
        **({"final_submission_dispatch": llm._submission_dispatch} if getattr(llm, "_final_submission", False) else {}),
        "writer_thinking": provider.writer_thinking,
        "chat_dispatches": getattr(llm, "_chat_dispatches", []),
        **({"responses_dispatches": llm._responses_dispatches}
           if getattr(llm, "_responses_dispatches", None) else {}),
        "calls": [row.model_dump(mode="json") for row in usage],
        "reported_token_totals": totals, "usage_complete": complete,
        "dispatch_limit": llm._call_limit, "dispatch_count": len(llm._dispatches),
        "input_token_estimates": list(llm._dispatches), "blocked_reason": llm._blocked_reason,
        "input_token_limit_per_call": provider.input_cap, "output_token_limit_per_call": provider.output_cap,
        "reasoning_effort": provider.effort,
        "reported_subtotal_usd_without_cache_discount": reported_estimate,
        "estimated_cost_usd_without_cache_discount": reported_estimate if complete else None,
        "estimated_cost_usd_with_cache_rates": adjusted if complete else None,
    })
