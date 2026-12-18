"""Verify recorded SDK trajectories and public history."""
import json
import re
from hashlib import sha256


def _json(path):
    return json.loads(path.read_text())


def _verify_trace(stage, usage, *, trace_root=None):
    turns = usage["sdk_turns"]
    if not turns:
        raise ValueError("missing SDK turn ledger")
    expected = {}
    for turn in turns:
        cid = turn["conversation_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", cid):
            raise ValueError("invalid conversation id")
        end = turn["start_event_index"] + turn["event_count"]
        expected[cid] = max(end, expected.get(cid, 0))
    if trace_root is None:
        protocol = _json(stage / "protocol.json") if stage.name != "draft" else {}
        focused = protocol.get("revision_context") == "focused"
        if focused and set(expected) != {protocol["revision_conversation"]}:
            raise ValueError("unexpected focused SDK conversation")
        trace_root = stage if focused else stage.parent / "draft"
    traces = {}
    for cid, end in expected.items():
        if not end:
            raise ValueError("incomplete SDK trajectory")
        trace = trace_root / "trajectory" / cid
        state = _json(trace / "base_state.json")
        paths = sorted((trace / "events").glob("event-*.json"))
        if len(paths) != end or state["id"].replace("-", "") != cid:
            raise ValueError("incomplete SDK trajectory")
        events = [_json(path) for path in paths]
        if state["leaf_event_id"] != events[-1]["id"]:
            raise ValueError("incomplete SDK trajectory")
        for index, (path, event) in enumerate(zip(paths, events, strict=True)):
            if path.name != f"event-{index:05}-{event['id']}.json":
                raise ValueError("missing or mismatched SDK event")
        traces[cid] = events
    return traces


def _verify_public_history(stage, entries):
    from ..generation.submission.public_surface import public_surface

    known = set()
    for row in entries:
        path = stage / row["artifact"]
        if path.parent != stage or path.is_symlink() or not re.fullmatch(r"(candidate|repair)-[0-9]+\.py", path.name):
            raise ValueError("unexpected candidate path in public-only screening history")
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("public-only candidate digest mismatch")
        if public_surface(data.decode())["status"] == "private_access":
            raise ValueError("private API use in public-only screening history")
        known.add(row["sha256"])
    if stage.name != "draft":
        selected = stage / "selected.py"
        if selected.is_symlink() or sha256(selected.read_bytes()).hexdigest() not in known:
            raise ValueError("selected candidate absent from public-only screening history")
