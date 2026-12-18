"""Check recorded submission repairs against the writer's own SDK events."""
from collections import Counter
from hashlib import sha256
import json
import re


def verify_recoveries(usage, traces, *, single=False):
    records = usage["submission_recoveries"]
    if not isinstance(records, list):
        raise ValueError("missing submission recovery ledger")
    actions = Counter()
    for turn in usage["sdk_turns"]:
        start = turn["start_event_index"]
        events = traces[turn["conversation_id"]][start:start + turn["event_count"]]
        for event in events:
            if event.get("kind") == "ActionEvent" and event.get("tool_name") == "submit_test":
                actions[event["tool_call"]["arguments"]] += 1
    chats = usage.get("chat_dispatches", [])
    chat_only = len(chats) == usage["dispatch_count"]
    previous = removed = 0
    for record in records:
        dispatch = record["dispatch"]
        if type(dispatch) is not int or not previous < dispatch <= usage["dispatch_count"]:
            raise ValueError("invalid submission recovery dispatch")
        previous = dispatch
        raw = next((s for s, count in actions.items()
                    if count and sha256(s.encode()).hexdigest() == record["arguments_sha256"]), None)
        if not raw:
            raise ValueError("unmatched recovered submission")
        actions[raw] -= 1
        if record.get("kind") == "source_index":
            from ..generation.submission.submission_recovery import recover_description

            args = json.loads(raw)
            if record["original_behavior"] is None:
                args.pop("behavior")
            else:
                args["behavior"] = record["original_behavior"]
            rebuilt = recover_description(json.dumps(args))
            if (not rebuilt or rebuilt[0] != raw or record != {"dispatch": dispatch, **rebuilt[1]}
                    or chat_only and chats[dispatch - 1].get("returned_tools") != ["submit_test"]):
                raise ValueError("Invalid source index recovery")
            continue
        if record.get("kind") == "single_submission":
            selected, returned = record["selected"], record["returned"]
            if (not single or not isinstance(returned, list) or len(returned) < 2
                    or type(selected) is not int or not 0 <= selected < len(returned)
                    or returned[selected] != record["arguments_sha256"]
                    or not all(re.fullmatch("[a-f0-9]{64}", digest) for digest in returned)):
                raise ValueError("invalid single submission ledger")
            if chat_only and chats[dispatch - 1]["returned_tools"].count("submit_test") != len(returned):
                raise ValueError("submission batch disagrees with returned tools")
            removed += len(returned) - 1
            continue
        parts = record["fragments"]
        if not 2 <= len(parts) <= 4:
            raise ValueError("invalid submission recovery size")
        if chat_only and chats[dispatch - 1].get("returned_tools") != ["submit_test"] * len(parts):
            raise ValueError("submission recovery disagrees with returned tools")
        removed += len(parts) - 1
        fields = []
        for part in parts:
            keys = part["keys"]
            if (not isinstance(keys, list) or not keys or {"source", "behavior"} <= set(keys)
                    or not re.fullmatch("[a-f0-9]{64}", part["arguments_sha256"])):
                raise ValueError("invalid submission fragment")
            fields.extend(keys)
        args = json.loads(raw)
        if (sorted(fields) != sorted(args) or not set(args) <= {"source", "behavior", "summary", "security_risk"}
                or any(sha256(args[k].encode()).hexdigest() != record[k + "_sha256"] for k in ("source", "behavior"))):
            raise ValueError("recovered submission fields disagree with SDK action")
    for raw, count in actions.items():
        if count and "Automatic source index, no writer rationale" in raw:
            args = json.loads(raw)
            if str(args.get("behavior", "")).startswith("[Automatic source index, no writer rationale, "):
                raise ValueError("Unaccounted source index recovery")
    if chat_only and all(isinstance(chat.get("returned_tools"), list) for chat in chats):
        expected = sum(chat["returned_tools"].count("submit_test") for chat in chats)
        if expected != actions.total() + len(records) + removed:
            raise ValueError("unaccounted submit_test calls")
