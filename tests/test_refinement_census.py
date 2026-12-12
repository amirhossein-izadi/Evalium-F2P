"""Offline checks for SDK trace attribution. No Docker or provider is needed."""

import json
import runpy
from pathlib import Path

import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/refinement_census.py"))
census = tool["census"]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def lookup(request, response):
    return [
        {
            "kind": "ActionEvent",
            "id": request,
            "tool_name": "read_source",
            "tool_call_id": request,
            "llm_response_id": response,
            "action": {"path": "api.py"},
        },
        {
            "kind": "ObservationEvent",
            "action_id": request,
            "tool_name": "read_source",
            "tool_call_id": request,
            "observation": {"payload": "1: x = 42"},
        },
    ]


@pytest.mark.parametrize("focused", [True, False])
def test_skip_inherited_events_and_group_multiple_actions_by_response(tmp_path, focused):
    write(tmp_path / "cohort.json", {"model": "m", "instances": ["case"], "arms": ["guided"]})
    for stage, cid, response in [("draft", "a" * 32, "d"), ("guided", "b" * 32, "r")]:
        current = lookup("q1", response)
        if stage == "guided":
            current += lookup("q2", response)
        inherited = lookup("parent", "d") if stage == "guided" and not focused else []
        root = tmp_path / "case" / stage
        trace = root if focused else tmp_path / "case/draft"
        for i, event in enumerate(inherited + current):
            path = trace / "trajectory" / cid / "events" / f"event-{i:05}-fixture.json"
            write(path, event)
        write(
            root / "usage.json",
            {
                "model": "m",
                "dispatch_count": 1,
                "usage_complete": True,
                "calls": [{"response_id": response}],
                "sdk_turns": [
                    {
                        "conversation_id": cid,
                        "tool_actions": {"read_source": len(current) // 2},
                        "start_event_index": len(inherited),
                        "event_count": len(current),
                    }
                ],
            },
        )
    result = census(tmp_path)
    assert not result["gaps"]
    assert result["totals"]["identical_draft_lookups"] == 2
    assert result["totals"]["lookup_only"] == result["totals"]["dispatches"] == 1
    path.unlink()
    incomplete = census(tmp_path)
    assert incomplete["gaps"] == [["case", "guided", "ValueError"]]
    assert incomplete["assigned_stages"] == 1 and not incomplete["totals"]


def test_missing_draft_keeps_assigned_denominator(tmp_path):
    write(tmp_path / "cohort.json", {"model": "m", "instances": ["case"], "arms": ["baseline", "guided"]})
    report = census(tmp_path)
    assert report["assigned_stages"] == 2
    assert report["gaps"] == [["case", "draft", "FileNotFoundError"]]


def test_schema_replay_uses_original_wire_arguments_and_separates_regressions():
    def event(args, accepted):
        return {
            "kind": "ActionEvent",
            "tool_name": "read_source",
            "action": args if accepted else None,
            "tool_call": {"arguments": json.dumps(args)},
        }

    events = [
        event({"symbol": "send"}, True),
        event({"path": "src.py", "lines": 200}, False),
        event({"path": "src.py", "start": 0}, False),
    ]
    assert tool["check_lookups"](events, "grounded_v3") == {
        "read_source.preserved": 1,
        "read_source.now_valid": 1,
        "read_source.still_invalid": 1,
    }
    assert tool["check_lookups"](events, "routes")["read_source.regressed"] == 1
