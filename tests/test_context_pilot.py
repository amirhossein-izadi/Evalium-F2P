import json
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evalium.cache import materialize
from evalium.case import sha
from evalium.experiment.parallel import parallel_rows
from evalium.experiment.runner import _validate_resume_pins
from evalium.generation.coverage_context import OMISSION_NOTE, coverage_context
from evalium.generation.tools.pagination import EXCERPT_CHARS
from evalium.leakage import audit_experiment


def test_coverage_context_shows_only_registered_production_targets(tmp_path):
    source = "def run(args):\n    if args:\n        return 1\n    return 0\n"
    (tmp_path / "api.py").write_text(source)
    (tmp_path / "test_api.py").write_text("hidden_developer_assertion = 42\n")
    (tmp_path / "alias.py").symlink_to(tmp_path / "api.py")
    changed = {path: [3] for path in ("api.py", "test_api.py", "alias.py")}
    excerpt = coverage_context(tmp_path, changed, [{"file": path, "line": 3} for path in changed],
                               [{"file": "api.py", "from": 2, "to": 4}])
    assert excerpt == ("api.py (head)\n1: def run(args):\n2 #TO_COVER:     if args:\n"
                       "3 #TO_COVER:         return 1\n4 #TO_COVER:     return 0\n\n" + OMISSION_NOTE)


def test_coverage_context_reads_after_an_oversized_line_in_a_large_file(tmp_path):
    (tmp_path / "large.py").write_text("#" + "a" * (256 * 1024) + "\n\ndef public():\n    return 42\n")
    excerpt = coverage_context(tmp_path, {"large.py": [3, 4]},
                               [{"file": "large.py", "line": line} for line in (2, 4)], [])
    assert "4 #TO_COVER:     return 42" in excerpt
    assert "2 #TO_COVER: " in excerpt
    assert "a" * 50 not in excerpt
    assert OMISSION_NOTE in excerpt and len(excerpt) <= EXCERPT_CHARS


def test_parallel_resume_preserves_seed_image_identity(tmp_path):
    path = tmp_path / "images.json"
    image = "sha256:" + "1" * 64
    digest = "sha256:" + "2" * 64
    upgraded = {"image_id": image, "manifest_digest": digest}
    with pytest.raises(ValueError, match="pins are missing"):
        _validate_resume_pins(path, {"pr": image})
    path.write_text(json.dumps({"pr": upgraded}))
    _validate_resume_pins(path, {"pr": image})
    _validate_resume_pins(path, {"pr": upgraded})
    with pytest.raises(ValueError, match="differs"):
        _validate_resume_pins(path, {"pr": dict(upgraded, manifest_digest=image)})


def test_leakage_adjudicates_only_full_base_lines_in_the_same_case(tmp_path):
    cache = tmp_path / "cache"
    root = tmp_path / "run"
    case = root / "models/m/pr"
    source = "assert public_function('caller evidence already visible before the PR') == 42"
    hidden = "assert restricted_function('oracle authored after the PR') == 'hidden'"
    alias_token = "assert public_function('" + "x" * 115 + "') == '"
    ambiguous_public = alias_token + "public'"
    ambiguous_hidden = alias_token + "private'"
    base = tmp_path / "api.py"
    base.write_text(source + "\n" + ambiguous_public + "\n")
    (root / "developer").mkdir(parents=True)
    (root / "developer/comparison.json").write_text(json.dumps([
        {"instance": "pr", "review_sources": {"test": "\n".join([source, hidden, ambiguous_hidden])}},
    ]))
    key = sha(b"image/revision/tree")

    def archive(stream):
        with tarfile.open(fileobj=stream, mode="w") as snapshot:
            snapshot.add(base, arcname="api.py")

    materialize(cache / "sources" / f"{key}.tar", archive)
    event = case / "draft/trajectory/cid/events/event-00001-observation.json"
    event.parent.mkdir(parents=True)
    (event.parent / "event-00000-action.json").write_text(json.dumps({
        "kind": "ActionEvent", "tool_name": "read_source", "id": "read", "tool_call_id": "call",
        "action": {"kind": "InspectSource", "path": "api.py", "revision": "base"},
    }))
    event.write_text(json.dumps({"kind": "ObservationEvent", "action_id": "read", "tool_call_id": "call",
                                 "tool_name": "read_source", "observation": {
        "payload": f"base api.py\n1: {source}\n2: {ambiguous_public}", "is_error": False,
    }}))
    (case / "result.json").write_text(json.dumps({"instance": "pr", "image_id": "image", "base_commit": "revision",
                                                  "provisioning": {"source_tree": "tree"}}))
    candidate = case / "draft/candidate-1.py"
    candidate.write_text(source + "\n" + hidden + "\n" + ambiguous_hidden + "\nFAIL_TO_PASS\n")
    (event.parent / "event-00002-submit.json").write_text(json.dumps({
        "kind": "ActionEvent", "tool_name": "submit_test", "action": {"source": candidate.read_text()},
    }))
    (candidate.parent / "usage.json").write_text(json.dumps({
        "sdk_turns": [{"conversation_id": "cid", "start_event_index": 0, "event_count": 3}],
    }))
    with patch("evalium.leakage.audit._inventory", return_value=[]):
        report = audit_experiment(root, cache)
        assert report["status"] == "findings"
        assert {h["token"] for h in report["hits"]} == {hidden, ambiguous_hidden[:100], "FAIL_TO_PASS"}
        assert len(report["public_source_matches"]) == 3
        assert report["public_source_matches"][0]["sources"] == [{"revision": "base", "path": "api.py", "line": 1}]
        (cache / "sources" / f"{key}.tar.sha256").write_text("incorrect\n")
        assert not audit_experiment(root, cache)["public_source_matches"]


def test_leakage_binds_legacy_numbered_source_to_same_trace_action(tmp_path):
    cache = tmp_path / "cache"
    root = tmp_path / "run"
    case = root / "models/m/pr"
    line = "assert public_function('preexisting setup copied from base evidence') == 42"
    base = tmp_path / "api.py"
    base.write_text(line + "\n")
    (root / "developer").mkdir(parents=True)
    (root / "developer/comparison.json").write_text(json.dumps([{"instance": "pr", "review_sources": {"test": line}}]))

    def archive(stream):
        with tarfile.open(fileobj=stream, mode="w") as snapshot:
            snapshot.add(base, arcname="api.py")

    materialize(cache / "sources" / f"{sha(b'image/revision/tree')}.tar", archive)
    events = case / "draft/trajectory/cid/events"
    events.mkdir(parents=True)
    (case / "result.json").write_text(json.dumps({"instance": "pr", "image_id": "image", "base_commit": "revision",
                                                  "provisioning": {"source_tree": "tree"}}))
    action = events / "event-00001-action.json"
    action.write_text(json.dumps({"kind": "ActionEvent", "tool_name": "read_source", "id": "action",
                                  "tool_call_id": "read-call",
                                  "action": {"kind": "ReadSource", "path": "api.py", "start": 1, "lines": 1}}))
    event = events / "event-00002-observation.json"
    observation = {"kind": "ObservationEvent", "tool_name": "read_source", "action_id": "action",
                   "tool_call_id": "different-call", "observation": {"payload": f"1: {line}", "is_error": False}}
    with patch("evalium.leakage.audit._inventory", return_value=[]):
        event.write_text(json.dumps(observation))
        assert len(audit_experiment(root, cache)["hits"]) == 1
        event.write_text(json.dumps({**observation, "tool_call_id": "read-call"}))
        report = audit_experiment(root, cache)
        assert report["status"] == "clean"
        assert report["public_source_matches"][0]["sources"] == [{"revision": "base", "path": "api.py", "line": 1}]


def test_parallel_workers_recover_existing_checkpoints_in_separate_processes(tmp_path):
    from evalium.provider import Provider
    from pydantic import SecretStr

    rows = [{"instance_id": instance} for instance in ("first", "second")]
    for row in rows:
        instance = row["instance_id"]
        directory = tmp_path / instance
        directory.mkdir()
        (directory / "result.json").write_text(json.dumps({"instance": instance, "phase": "complete", "status": "ready"}))
    provider = Provider("unused-test-model", SecretStr("mock-key"), {})
    results = list(parallel_rows(SimpleNamespace(), rows, tmp_path, provider, None, [], {}, jobs=2))
    assert {record["instance"] for record in results} == {"first", "second"}
