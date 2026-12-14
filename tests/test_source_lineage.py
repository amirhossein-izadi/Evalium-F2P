"""The same PR may have several independent writer histories."""

import json
import tarfile
from unittest.mock import patch

import pytest

from evalium.cache import materialize
from evalium.case import sha
from evalium.leakage import audit_experiment


LINE = "assert public_function('caller evidence already visible before the PR') == 42"
TEST = LINE + "\n"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "study"
    case = root / "models/model/pr"
    cache = tmp_path / "cache"
    write(root / "developer/comparison.json", [{"instance": "pr", "review_sources": {"test": TEST}}])
    write(case / "result.json", {"instance": "pr", "base_commit": "base", "image_id": "image",
                                 "provisioning": {"source_tree": "tree"}})
    base = tmp_path / "api.py"
    base.write_text(TEST)

    def archive(stream):
        with tarfile.open(fileobj=stream, mode="w") as snapshot:
            snapshot.add(base, arcname="api.py")

    materialize(cache / "sources" / f"{sha(b'image/base/tree')}.tar", archive)

    def audit():
        with patch("evalium.leakage.audit._inventory", return_value=[]):
            return audit_experiment(root, cache)

    return case, audit


def read(events, index=0, response="lookup"):
    write(events / f"event-{index:05}-read.json", {
        "kind": "ActionEvent", "tool_name": "read_source", "id": "read", "tool_call_id": "call",
        "action": {"kind": "InspectSource", "path": "api.py", "revision": "base"},
        "llm_response_id": response,
    })
    write(events / f"event-{index + 1:05}-seen.json", {
        "kind": "ObservationEvent", "tool_name": "read_source", "tool_call_id": "call", "action_id": "read",
        "observation": {"payload": f"base api.py\n1: {LINE}", "is_error": False},
    })


def submit(events, index=3):
    write(events / f"event-{index:05}-submit.json", {
        "kind": "ActionEvent", "tool_name": "submit_test", "action": {"source": TEST},
        "llm_response_id": "writer",
    })


def fork(case, *, focused=False):
    stage = case / "baseline"
    protocol = {"arm": "baseline", "draft_conversation": "initial", "revision_conversation": "baseline",
                "draft_sha256": sha(b"original")}
    if focused:
        protocol["revision_context"] = "focused"
    write(stage / "protocol.json", protocol)
    write(stage / "usage.json", {"sdk_turns": [
        {"conversation_id": "baseline", "start_event_index": 3, "event_count": 4},
    ]})
    (stage / "candidate-2.py").write_text(TEST)
    (stage / "selected.py").write_text(TEST)
    return (stage if focused else case / "draft") / "trajectory/baseline/events"


@pytest.mark.parametrize("scenario", ["sibling", "future", "same_response", "resubmission", "focused", "no_turn"])
def test_other_histories_cannot_explain_a_submission(experiment, scenario):
    case, audit = experiment
    trace = fork(case, focused=scenario == "focused")
    submit(trace)
    if scenario == "sibling":
        read(case / "draft/trajectory/guided/events")
    elif scenario == "future":
        read(trace, 4)
    elif scenario == "same_response":
        read(trace, response="writer")
    elif scenario == "resubmission":
        read(trace, 4)
        submit(trace, 6)
    elif scenario == "focused":
        read(case / "draft/trajectory/initial/events")
    else:
        read(trace)
        write(case / "baseline/usage.json", {"sdk_turns": []})
    result = audit()
    assert result["status"] == "findings"
    hits = {hit["file"].split("/")[-1] for hit in result["hits"]}
    assert {"candidate-2.py", "selected.py"} <= hits
    if scenario != "no_turn":
        assert "event-00003-submit.json" in hits


def test_actually_inherited_draft_read_is_visible_to_a_fork(experiment):
    case, audit = experiment
    trace = fork(case)
    read(case / "draft/trajectory/initial/events")
    submit(trace)
    assert audit()["status"] == "findings"
    # The SDK copies the ancestor event prefix into a full-history fork.
    read(trace)
    result = audit()
    assert result["status"] == "clean"
    assert len(result["public_source_matches"]) == 5


def test_fork_anchor_is_bound_to_original_draft_submission(experiment):
    case, audit = experiment
    trace = fork(case)
    protocol = case / "baseline/protocol.json"
    write(protocol, {**json.loads(protocol.read_text()), "draft_sha256": sha(TEST.encode())})
    write(case / "draft/usage.json", {"sdk_turns": [
        {"conversation_id": "initial", "start_event_index": 0, "event_count": 4},
    ]})
    read(trace)
    submit(trace)
    assert audit()["status"] == "findings"
    initial = case / "draft/trajectory/initial/events"
    read(initial)
    submit(initial)
    assert audit()["status"] == "clean"


def test_tool_declaring_a_different_snapshot_does_not_prove_base_access(experiment):
    case, audit = experiment
    trace = fork(case)
    read(trace)
    submit(trace)
    action = trace / "event-00000-read.json"
    document = json.loads(action.read_text())
    document["action"]["revision"] = "head"
    write(action, document)
    report = audit()
    assert report["status"] == "findings"
    assert report["public_source_matches"] == []
