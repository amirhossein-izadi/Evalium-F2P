"""Match preview calls to measured evidence."""
import json
from hashlib import sha256

from .traces import _json, _verify_trace


def _preview_event_ids(traces):
    return {event["id"] for events in traces.values() for event in events
            if event.get("tool_name") == "check_test" and event.get("kind") in {"ActionEvent", "ObservationEvent"}}


def _preview_events(turns, traces, inherited):
    expected_ids = _preview_event_ids(traces) - inherited
    pending = {}
    seen = set()
    for turn in turns:
        start, count = turn["start_event_index"], turn["event_count"]
        events = traces[turn["conversation_id"]]
        if start < 0 or count < 0 or start + count > len(events):
            raise ValueError("invalid SDK turn range")
        actions = 0
        for event in events[start:start + count]:
            if event.get("tool_name") != "check_test" or event.get("kind") not in {"ActionEvent", "ObservationEvent"}:
                continue
            event_id = event["id"]
            if event_id not in expected_ids or event_id in seen:
                raise ValueError("inherited or duplicate preview event in SDK turn")
            seen.add(event_id)
            if event["kind"] == "ActionEvent":
                source = event["action"]["source"]
                pending[event_id] = (event["tool_call_id"], sha256(source.encode()).hexdigest())
                actions += 1
            else:
                expected = pending.pop(event["action_id"], None)
                if expected is None or event["tool_call_id"] != expected[0] or event["observation"]["is_error"]:
                    raise ValueError("unbound preview observation")
                yield expected[1], json.loads(event["observation"]["payload"])
        if actions != turn.get("tool_actions", {}).get("check_test", 0):
            raise ValueError("preview action count disagrees with trajectory")
    if pending:
        raise ValueError("preview actions missing observations")
    if seen != expected_ids:
        raise ValueError("SDK turns omit preview events")


def _verify_previews(stage, turns, traces=None, inherited=frozenset(), *, instance=None):
    from ..scoring.evaluation import preview_verdict
    from ..execution.sandbox import reference_verdict

    if traces is None:
        traces = _verify_trace(stage, {"sdk_turns": turns})
    previews = list(_preview_events(turns, traces, inherited))
    path = stage / "previews.json"
    if not previews and not path.exists():
        return
    ledger = _json(path)
    if not isinstance(ledger, list) or not ledger:
        raise ValueError("incomplete preview ledger")
    cache = {}
    index = 0
    for digest, feedback in previews:
        if feedback["sha256"] != digest or feedback["preview"] is not True:
            raise ValueError("preview feedback does not identify its action")
        if digest in cache:
            if feedback != cache[digest]:
                raise ValueError("cached preview feedback changed")
            continue
        if index >= len(ledger):
            raise ValueError("missing execution record for preview")
        row = ledger[index]
        observations = row["observations"]
        if (row["sha256"] != digest or row["feedback"] != feedback
                or [ob["revision"] for ob in observations] != ["base", "head"]
                or feedback["base"] != [observations[0]["status"]]
                or feedback["head"] != [observations[1]["status"]]):
            raise ValueError("inconsistent preview entry")
        index += 1
        score = reference_verdict(observations, instance)
        verdict = preview_verdict(score)
        if feedback["screening_verdict"] != verdict or feedback["base_failure_kind"] != score["failure_kind"]:
            raise ValueError("preview verdict disagrees with observations")
        if verdict != "infrastructure_failure":
            cache[digest] = feedback
    if index != len(ledger):
        raise ValueError("unmatched preview execution records")
