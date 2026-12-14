import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from evalium.artifacts import write_json
from evalium.case import Case, sha
from evalium.experiment import draft_replay as replay


@pytest.fixture
def interrupted(tmp_path):
    for name in ("draft", "guided"):
        stage = tmp_path / name
        stage.mkdir()
        (stage / "candidate-1.py").write_bytes(b"anchor")
        (stage / "candidate-2.py").write_bytes(b"other")
        write_json(stage / "screening.json", [
            {"artifact": f"candidate-{i}.py", "sha256": sha(data), "behavioral_candidate": True}
            for i, data in enumerate((b"anchor", b"other"), start=1)
        ])
    write_json(stage / "protocol.json", {"draft_sha256": sha(b"anchor"), "arm": "guided"})
    write_json(stage / "usage.json", {"dispatch_count": 1, "usage_complete": False,
                                      "sdk_turns": [{"last_conversation_error": {
                                          "code": "LLMServiceUnavailableError"}}]})
    record = {"instance": tmp_path.name, "status": "error", "finished": True,
              "conversation_errors": replay.stage_failures(tmp_path, ["guided"]),
              "dataset_revision": replay.DATASET_REVISION, "base_commit": "base",
              "patch_sha256": sha(b"fix"), "panel": {"pytest": ["test"]},
              "image_source": "published", "image_id": "original", "sandbox_timeout_seconds": 80}
    write_json(tmp_path / "result.json", record)
    return tmp_path, record


def test_recheck_uses_shared_draft_and_pinned_environment_without_rewriting_run(interrupted, monkeypatch):
    directory, record = interrupted
    before = {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    box = SimpleNamespace(image="original", case=Case(None, directory, directory, directory, "fix"))
    public = {"base_commit": "base", "patch": "fix"}

    @contextmanager
    def prepare(cache, row, **options):
        assert row == public and options == dict(pinned="original", policy="cached", source="published")
        yield None, box, [record["panel"]]

    monkeypatch.setattr(replay, "prepare_verified", prepare)
    monkeypatch.setattr(replay, "load_public", lambda *_: [public])
    monkeypatch.setattr(replay, "final_score", lambda sandbox, source: (sandbox.native_panel, source))
    result = replay.replay_interrupted_draft(directory, directory)
    assert box.case.sandbox_timeout_seconds == 80
    assert result["analysis"] == "posthoc_draft_only"
    assert result["score"] == (record["panel"], b"anchor")
    assert before == {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("path", ["guided/candidate-1.py", "draft/candidate-1.py", "guided/usage.json"])
def test_reject_changed_source_or_missing_citation(interrupted, path):
    directory, record = interrupted
    (directory / path).write_bytes(b"{}")
    with pytest.raises(ValueError):
        replay.interrupted_anchor(directory, record)


def test_no_substitution_when_initial_candidate_was_invalid(interrupted):
    directory, record = interrupted
    for path in directory.glob("*/screening.json"):
        ledger = json.loads(path.read_bytes())
        ledger[0]["behavioral_candidate"] = False
        write_json(path, ledger)
    assert replay.interrupted_anchor(directory, record) is None


def test_draft_failure_cannot_become_an_arm_result(interrupted):
    directory, record = interrupted
    record["conversation_errors"]["draft"] = record["conversation_errors"].pop("guided")
    assert replay.interrupted_anchor(directory, record) is None


def test_replay_cli_keeps_diagnostic_separate(interrupted, tmp_path, monkeypatch):
    directory, record = interrupted
    case = tmp_path / "study/models/m" / directory.name
    case.mkdir(parents=True)
    write_json(case / "result.json", record)
    args = [str(case), "--cache", str(tmp_path), "--output"]
    with pytest.raises(SystemExit):
        replay.main([*args, str(tmp_path / "study/results")])
    monkeypatch.setattr(replay, "interrupted_anchor", lambda *_: b"anchor")
    monkeypatch.setattr(replay, "replay_interrupted_draft", lambda *_: {
        "status": "replayed", "candidate_sha256": sha(b"anchor"),
        "original_result_sha256": sha((case / "result.json").read_bytes()),
    })
    destination = tmp_path / "diagnostic"
    replay.main([*args, str(destination)])
    assert (destination / "draft.py").read_bytes() == b"anchor"
    assert (destination / "diagnostic.json").exists()
    assert list(case.iterdir()) == [case / "result.json"]
    with pytest.raises(SystemExit):
        replay.main([*args, str(destination)])
