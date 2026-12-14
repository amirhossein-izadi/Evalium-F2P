"""Reconcile the optional draft investigation and base caller evidence."""

import json
from pathlib import Path

from ..generation.handoff import HANDOFF, LOOKUPS, ReadyToWriteTest
from ..generation.prompts.rendering import handoff_message


def verify_traced_setup(evidence, enabled):
    if ("traced_setup" in evidence) != enabled:
        raise ValueError("Trace intervention mismatch")
    if not enabled:
        return
    setup = evidence["traced_setup"]
    if setup.get("revision") != "base" or not setup.get("status"):
        raise ValueError("Invalid setup provenance")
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


def verify_handoff(stage, usage, traces, *, enabled):
    path = stage / "handoff.json"
    if not enabled:
        if path.exists() or any(e.get("tool_name") == HANDOFF for events in traces.values() for e in events):
            raise ValueError("Unregistered investigation")
        return
    record = json.loads(path.read_bytes())
    cid = record["conversation"]
    limit = usage["dispatch_limit"] - 2
    before = record["dispatches"]
    if (set(traces) != {cid} or limit < 2 or record["limit"] != limit or type(before) is not int
            or not 1 <= before <= min(limit, usage["dispatch_count"])):
        raise ValueError("Invalid investigation budget")
    pending = {}
    plan = None
    writing = False
    for event in traces[cid]:
        kind, tool = event.get("kind"), event.get("tool_name")
        if kind == "MessageEvent" and event.get("source") == "user" and plan:
            parts = event["llm_message"]["content"]
            if not writing:
                if [p.get("text") for p in parts] != [handoff_message("write_from_plan")]:
                    raise ValueError("Unverified writing instruction")
                writing = True
        if kind == "ActionEvent":
            if tool == HANDOFF and plan is None:
                pending[event["id"]] = event
            elif tool not in ({"submit_test"} if writing else LOOKUPS) or (plan and not writing):
                raise ValueError("Out-of-phase writer action")
        if kind == "ObservationEvent" and tool == HANDOFF:
            action = pending.pop(event["action_id"])
            if action["tool_call_id"] != event["tool_call_id"]:
                raise ValueError("Mismatched handoff tool call")
            if event["observation"]["is_error"] is False:
                fields = {key: action["action"][key] for key in ReadyToWriteTest.__annotations__}
                ReadyToWriteTest(**fields)
                plan = fields
    if (pending or record["plan"] != plan or writing != bool(plan)
            or record["status"] != ("ready" if plan else "no_valid_plan")
            or (not writing and ((stage / "screening.json").exists() or usage["dispatch_count"] != before))):
        raise ValueError("Invalid investigation evidence")
