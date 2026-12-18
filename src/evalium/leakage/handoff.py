"""Reconcile the optional draft investigation and base caller evidence."""

import json
from pathlib import Path

from ..artifacts import sha
from ..config.writer import investigation_limit
from ..generation.pipeline.handoff import (
    BOUNDARIES, HANDOFF, LOOKUPS, TRANSITION, canonical_plan, lookup_available, plan_fields, writing_instruction,
)


def verify_traced_setup(evidence, enabled):
    if ("traced_setup" in evidence) != enabled:
        raise ValueError("Trace intervention mismatch")
    if not enabled:
        return
    setup = evidence["traced_setup"]
    if setup.get("revision") != "base" or not setup.get("status"):
        raise ValueError("Invalid setup provenance")
    if "attempts" in setup:
        from ..generation.context.trace_selection import MAX_TRACES
        attempts = setup["attempts"]
        if (not 1 <= len(attempts) <= MAX_TRACES + 1
                or len({a["target"] for a in attempts}) != len(attempts)
                or any(not a["status"] or a["status"] == "found" for a in attempts[:-1])
                or (setup["status"] == "found") != (attempts[-1]["status"] == "found")):
            raise ValueError("Invalid trace search history")
    if setup["status"] == "found":
        blocks = setup["blocks"]
        first = blocks[0]
        caller = setup["route"][0]
        if first["kind"] != "caller" or (first["path"], first["start_line"]) != (caller["path"], caller["line"]):
            raise ValueError("Setup does not match the traced caller")
        for block in blocks:
            path = Path(block["path"])
            if (path.is_absolute() or any(p.startswith(".") for p in path.parts)
                    or block["start_line"] < 1 or not block["source"].strip()
                    or len(block["source"].split("\n")) != block["end_line"] - block["start_line"] + 1):
                raise ValueError("Invalid trace citation")


def _routed_flags(stage, record, events, flags, calls):
    from ..generation.design.counterexamples import route
    from ..config.writer import stable_catalog
    from ..generation.prompts.rendering import draft_usage_guidance, handoff_message

    from ..generation.design.output_routes import output_route

    from ..generation.design.contrast_inputs import contrast_route

    late = bool({"branch_counterexample", "distinguishing_input", "contrast_assertions"}.intersection(flags))
    if not late and "adaptive_counterexample" not in flags:
        if "counterexample_route" in record:
            raise ValueError("Unexpected counterexample route")
        return flags
    decision = record.get("counterexample_route")
    first = next((e for e in events if e["kind"] == "MessageEvent" and e.get("source") == "user"), None)
    if not isinstance(decision, dict) or first is None:
        raise ValueError("Missing counterexample evidence")
    prompt = first["llm_message"]["content"][0]["text"]
    suffix = handoff_message("challenge") if not late and decision.get("enabled") else ""
    if "contrast_assertions" in flags:
        suffix += handoff_message("plan_check")
    if record["limit"] < calls - 2:
        suffix += handoff_message("reserve")
    if stable_catalog(flags):
        suffix += handoff_message("window", boundary=HANDOFF)
    base = stage / "base-usage.json"
    if base.exists():
        suffix += "\n" + draft_usage_guidance(json.loads(base.read_bytes()))
    size = decision.get("patch_chars")
    if type(size) is not int or not 0 <= size <= len(prompt) or not prompt.endswith(suffix):
        raise ValueError("Invalid counterexample prompt")
    text = prompt.removesuffix(suffix)
    start = len(text) - size
    classify = output_route if late else route
    if "contrast_assertions" in flags:
        classify = contrast_route
    if not text[:start].endswith("\nProduction diff:\n") or classify(text[start:]) != decision:
        raise ValueError("Counterexample route does not match the public patch")
    return [*flags, "counterexample_plan"] if not late and decision["enabled"] else flags


def _verify_repair_catalog(usage, events, before):
    """Allow narrowing only for the charged, rejected first writing call."""
    rows = (usage.get("chat_dispatches") or []) + (usage.get("responses_dispatches") or [])
    if len(rows) != usage["dispatch_count"] or not rows:
        raise ValueError("Missing repair catalog records")
    fallback = any(e.get("kind") == "ConversationErrorEvent" and
                   e.get("detail") == "inactive_phase_tool" for e in events)
    summaries = {e["id"] for e in events if e.get("kind") == "Condensation" and e.get("id")}
    first = None
    narrow = None
    for i, row in enumerate(rows):
        digest = row.get("tools_sha256")
        if row.get("purpose") == "compaction":
            if (row.get("summary_status") == "failed" and "condensation_id" not in row
                    and digest == sha(b"[]") and not row.get("returned_tools")):
                continue
            if row.get("condensation_id") not in summaries or digest != sha(b"[]"):
                raise ValueError("Unverified compaction in repair catalog")
            summaries.remove(row["condensation_id"])
            continue
        if first is None:
            first = digest
        if row.get("stable_tools") is True and digest == first and narrow is None and digest:
            continue
        if (not fallback or i < before + 1 or row.get("stable_tools") is not False
                or not digest or digest == first or (narrow is not None and digest != narrow)):
            raise ValueError("Unexpected repair catalog change")
        narrow = digest
    if first is None or summaries:
        raise ValueError("Incomplete repair catalog")


def verify_handoff(stage, usage, traces, *, enabled, flags=(), investigation_only=False):
    path = stage / "handoff.json"
    if not enabled:
        if path.exists() or any(e.get("tool_name") in BOUNDARIES for events in traces.values() for e in events):
            raise ValueError("Unregistered investigation")
        return
    record = json.loads(path.read_bytes())
    cid = record["conversation"]
    limit = investigation_limit(usage["dispatch_limit"], flags)
    before = record["dispatches"]
    if (set(traces) != {cid} or limit < 2 or record["limit"] != limit or type(before) is not int
            or not 1 <= before <= min(limit, usage["dispatch_count"])):
        raise ValueError("Invalid investigation budget")
    if "stable_repair" in flags:
        _verify_repair_catalog(usage, traces[cid], before)
    flags = _routed_flags(stage, record, traces[cid], flags, usage["dispatch_limit"])
    from ..config.strategies import DesignStrategy
    try:
        DesignStrategy.from_flags(flags)
    except ValueError as exc:
        raise ValueError("Unverified writing instruction") from exc
    transition = "phase_only" in flags
    boundary = TRANSITION if transition else HANDOFF
    open_tools = "open_writing" in flags
    pending = {}
    plan = None
    status = "no_valid_plan"
    writing = rejected = lookup = False
    for event in traces[cid]:
        kind, tool = event.get("kind"), event.get("tool_name")
        if kind == "ConversationErrorEvent" and "post_plan_lookup" in flags:
            if writing:
                lookup = False
            elif not transition and not pending and plan is None:
                rejected = event.get("detail") == "inactive_phase_tool"
        if kind == "MessageEvent" and event.get("source") == "user" and not writing:
            texts = [p.get("text") for p in event["llm_message"]["content"]]
            if rejected and before == limit and texts == [writing_instruction("fallback", flags)]:
                status = "fallback"
            if status != "no_valid_plan":
                lookup = lookup_available(flags, status, before, usage["dispatch_limit"])
                instruction = writing_instruction(status, flags, record.get("counterexample_route"), plan, lookup=lookup)
                if pending or texts != [instruction]:
                    raise ValueError("Unverified writing instruction")
                writing = True
        if kind == "ActionEvent":
            rejected = False
            if writing:
                can_read = lookup or (open_tools and status != "fallback")
                if tool != "submit_test" and not (can_read and tool in LOOKUPS):
                    raise ValueError("Out-of-phase writer action")
                lookup = False
            elif pending or plan is not None:
                raise ValueError("Unexpected action at phase boundary")
            elif tool == boundary:
                pending[event["id"]] = event
            elif tool not in LOOKUPS:
                raise ValueError("Out-of-phase investigation action")
        if kind == "ObservationEvent" and tool in BOUNDARIES:
            action = pending.pop(event["action_id"])
            if tool != boundary or action["tool_call_id"] != event["tool_call_id"]:
                raise ValueError("Mismatched handoff tool call")
            if event["observation"]["is_error"] is False:
                if transition:
                    plan, status = {}, "transition"
                else:
                    fields = plan_fields(action["action"], "counterexample_plan" in flags)
                    plan, status = canonical_plan(fields), "ready"
            elif not transition and event["observation"]["is_error"] is True:
                rejected = True
    if investigation_only:
        if rejected and before == limit:
            status = "fallback"
        if (pending or writing or record["plan"] != plan or record["status"] != status
                or usage["dispatch_count"] != before or (stage / "screening.json").exists()):
            raise ValueError("Invalid shared investigation evidence")
        return
    if (pending or record["plan"] != plan or writing != (status != "no_valid_plan")
            or record["status"] != status
            or (not writing and ((stage / "screening.json").exists() or usage["dispatch_count"] != before))):
        raise ValueError("Invalid investigation evidence")
