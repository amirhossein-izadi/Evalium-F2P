"""Record response telemetry and persist per-stage model usage."""
import math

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
    row = fields.get("dispatch_row")
    if row is not None and getattr(response, "status", None):
        row["status"] = response.status
        detail = getattr(response, "incomplete_details", None)
        if getattr(detail, "reason", None):
            row["incomplete_reason"] = detail.reason
    cost = getattr(usage, "cost", None)
    if type(cost) in (float, int) and math.isfinite(cost) and cost >= 0:
        fields["reported_cost_usd"] = cost
        if row is not None:
            row["reported_cost_usd"] = cost
    # LiteLLM may normalize an empty usage object to zero counters. A chat
    # exchange here always has a prompt. Preserve unavailable measurements.
    if usage is None or not (getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0)):
        if fields.get("dispatched") and "reported_cost_usd" in fields:
            update_active(**fields)
        return
    prompt = getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None) or getattr(usage, "output_tokens_details", None)
    for key, source, name in (("input_tokens", usage, "prompt_tokens"), ("output_tokens", usage, "completion_tokens"),
                              ("input_tokens", usage, "input_tokens"), ("output_tokens", usage, "output_tokens"),
                              ("cache_read_tokens", prompt, "cached_tokens"),
                              ("cache_write_tokens", usage, "cache_creation_input_tokens"),
                              ("cache_write_tokens", prompt, "cache_write_tokens"),
                              ("reasoning_tokens", completion, "reasoning_tokens")):
        explicit = getattr(source, "model_fields_set", None)
        if explicit is not None and name not in explicit:
            continue
        value = getattr(source, name, None)
        if type(value) is int and value >= 0:
            fields[key] = value
            if row is not None:
                row[key] = value
    if chat is not None:
        chat["completion_tokens"] = fields.get("output_tokens")
        chat["reasoning_tokens"] = fields.get("reasoning_tokens")
    if input_rate is not None and output_rate is not None and {"input_tokens", "output_tokens"} <= fields.keys():
        fields["estimated_input_usd"] = fields["input_tokens"] * input_rate
        fields["estimated_output_usd"] = fields["output_tokens"] * output_rate
        fields["estimated_cost_usd"] = fields["estimated_input_usd"] + fields["estimated_output_usd"] + request_fee

    # Checkpoint the same span, never a second billable row. A hard exit may
    # prevent both the context manager and the stage ledger from closing.
    if fields.get("dispatched"):
        update_active(**fields)


def usage_profile(llm):
    """Summarize observed counters only. Never infer a cache hit from a stable prefix."""
    rows = getattr(llm, "_chat_dispatches", []) + getattr(llm, "_responses_dispatches", [])
    window = getattr(llm, "effective_max_input_tokens", None)
    peak = max((r["input_tokens"] for r in rows if "input_tokens" in r), default=None)
    prefixes = [(r["system_sha256"], r["tools_sha256"]) for r in rows
                if r.get("purpose") != "compaction" and "system_sha256" in r]
    costs = [r["reported_cost_usd"] for r in rows if "reported_cost_usd" in r]
    cache = [r for r in rows if "cache_read_tokens" in r and r.get("input_tokens", 0) > 0
             and r["cache_read_tokens"] + r.get("cache_write_tokens", 0) <= r["input_tokens"]]
    return {
        "context_window": window,
        "compact_at_tokens": getattr(llm, "compact_at_tokens", None),
        "peak_input_tokens": peak,
        "peak_input_fraction": peak / window if peak and window else None,
        "summary_calls": sum(r.get("purpose") == "compaction" for r in rows),
        "failed_summary_calls": sum(r.get("summary_status") == "failed" for r in rows),
        "prefix_comparisons": max(0, len(prefixes) - 1),
        "prefix_changes": sum(a != b for a, b in zip(prefixes, prefixes[1:])),
        "cache_read_measured_calls": len(cache),
        "cache_breakdown_complete": (len(cache) == len(llm._dispatches)
                                     and all("cache_write_tokens" in r for r in cache)),
        "cache_read_fraction": (sum(r["cache_read_tokens"] for r in cache) /
                                sum(r["input_tokens"] for r in cache)) if cache else None,
        "reported_cost_usd": sum(costs) if len(costs) == len(llm._dispatches) else None,
    }


def save_usage(conversation, provider, output):
    save_model_usage(conversation.agent.llm, provider, output, conversation.agent._sdk_turns)


def save_model_usage(llm, provider, output, sdk_turns):
    usage = [row.model_dump(mode="json") for row in llm.metrics.token_usages]
    rows = getattr(llm, "_chat_dispatches", []) + getattr(llm, "_responses_dispatches", [])
    profile = usage_profile(llm)
    complete = (len(usage) == len(llm._dispatches) and all(r["prompt_tokens"] > 0 for r in usage)
                and (not rows or len(rows) == len(usage) and all(
                    r.get("input_tokens") == call["prompt_tokens"] and r.get("output_tokens") == call["completion_tokens"]
                    for r, call in zip(rows, usage))))
    # Responses SDK metrics may omit writes. Align only complete, paired receipts;
    # a timeout must never shift a measurement onto the next response.
    if complete:
        for row, call in zip(rows, usage):
            for key in ("cache_read_tokens", "cache_write_tokens", "reasoning_tokens"):
                if row.get(key) is not None:
                    call[key] = row[key]
    totals = {name: sum(row[name] for row in usage) for name in
              ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")}
    prompt, completion = provider.token_rate("prompt"), provider.token_rate("completion")
    reported_estimate = adjusted = None
    if prompt is not None and completion is not None:
        request_fees = len(usage) * (provider.token_rate("request") or 0)
        reported_estimate = totals["prompt_tokens"] * prompt + totals["completion_tokens"] * completion + request_fees
        read, write = provider.token_rate("input_cache_read"), provider.token_rate("input_cache_write")
        # On this chat endpoint cached tokens are buckets within input, and
        # reasoning tokens a subset of completion. Never bill either twice.
        if ((not rows or profile["cache_breakdown_complete"])
                and all(row["cache_read_tokens"] + row["cache_write_tokens"] <= row["prompt_tokens"] for row in usage)
                and (not totals["cache_read_tokens"] or read is not None)
                and (not totals["cache_write_tokens"] or write is not None)):
            ordinary = totals["prompt_tokens"] - totals["cache_read_tokens"] - totals["cache_write_tokens"]
            adjusted = (ordinary * prompt + totals["completion_tokens"] * completion
                        + totals["cache_read_tokens"] * (read or 0) + totals["cache_write_tokens"] * (write or 0) + request_fees)
    write_json(output / "usage.json", {
        "model": provider.model, "catalog_pricing": provider.pricing,
        "usage_profile": profile,
        "sdk_turns": sdk_turns, "request_timeout_seconds": provider.request_timeout_seconds,
        **({"submission_recoveries": llm._submission_recoveries}
           if getattr(llm, "evalium_recover_submissions", False) else {}),
        **({"final_submission_dispatch": llm._submission_dispatch} if getattr(llm, "_final_submission", False) else {}),
        "writer_thinking": provider.writer_thinking,
        "chat_dispatches": getattr(llm, "_chat_dispatches", []),
        **({"responses_dispatches": llm._responses_dispatches}
           if getattr(llm, "_responses_dispatches", None) else {}),
        "calls": usage,
        "reported_token_totals": totals, "usage_complete": complete,
        "dispatch_limit": llm._call_limit, "dispatch_count": len(llm._dispatches),
        "input_token_estimates": list(llm._dispatches), "blocked_reason": llm._blocked_reason,
        "input_token_limit_per_call": provider.input_cap, "output_token_limit_per_call": provider.output_cap,
        "reasoning_effort": provider.effort,
        "reported_subtotal_usd_without_cache_discount": reported_estimate,
        "estimated_cost_usd_without_cache_discount": reported_estimate if complete else None,
        "estimated_cost_usd_with_cache_rates": adjusted if complete else None,
    })
