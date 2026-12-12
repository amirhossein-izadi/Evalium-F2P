from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from evalium import developer_backfill as replay
from evalium.case import sha


@pytest.fixture
def closed(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    case = root / "models/m/demo"
    case.mkdir(parents=True)
    (root / "developer").mkdir()
    (root / "developer/comparison.json").write_text("[]")
    (root / "frozen").mkdir()
    (root / "frozen/freeze.json").write_text("sealed")
    (root / "experiment.json").write_text(json.dumps(dict(
        models=[{"label": "m"}], instances=["demo"], compare_originals=True,
        image_source="published", dataset_revision=replay.DATASET_REVISION)))
    (root / "results.json").write_text('{"machine_stage":"complete_with_gaps"}')
    (root / "images.json").write_text('{"demo":{"image_id":"pin"}}')
    panel = {"family": "pytest", "target": "test_demo.py"}
    (case / "result.json").write_text(json.dumps(dict(
        phase="paired_generation", finished=True, status="error", runs=[], model_dispatch="started",
        dataset_revision=replay.DATASET_REVISION, patch_sha256=sha(b"patch"), base_commit="base",
        instance="demo", panel=panel, preflight=[{"status":"passed"}] * 2,
        image_id="pin", image_source="published")))
    monkeypatch.setattr(replay, "read_frozen", lambda path: [{"instance": "another"}])
    monkeypatch.setattr(replay, "load_public", lambda *a: [dict(base_commit="base", patch="patch")])
    monkeypatch.setattr(replay, "prepare_verified", lambda *a, **kw: nullcontext(
        ("image", SimpleNamespace(image=kw["pinned"]), [{"other": True}, panel])))
    return root


def test_backfill_separate_and_no_generated_success(tmp_path, closed, monkeypatch):
    monkeypatch.setattr(replay, "developer_rows", lambda *a: [{}])

    def compare(frozen, rows, original, sandbox, native):
        assert not rows and sandbox.native_panel == native and native["family"] == "pytest"
        return {"generated": [], "developer_repeatable_outcome_flip": True}

    monkeypatch.setattr(replay, "compare_instance", compare)
    result = replay.backfill(closed, "demo", tmp_path, tmp_path / "sidecar")
    assert result["source_freeze_sha256"] == sha(b"sealed")
    assert result["comparison"]["generated"] == []
    assert (closed / "developer/comparison.json").read_text() == "[]"


@pytest.mark.parametrize("changed", [{"model_dispatch": "pending"}, {"finished": False},
                                     {"base_commit": "wrong"}, {"image_id": "other"},
                                     {"runs": [{}]}, {"patch_sha256": "other"}])
def test_unsafe_backfill_stops_before_reading_hidden_tests(tmp_path, closed, changed, monkeypatch):
    path = closed / "models/m/demo/result.json"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), **changed}))
    monkeypatch.setattr(replay, "developer_rows", lambda *a: pytest.fail("premature developer access"))
    with pytest.raises(ValueError):
        replay.backfill(closed, "demo", tmp_path, tmp_path / "output")


def test_backfill_rejects_open_or_previously_compared_runs(tmp_path, closed):
    with pytest.raises(ValueError, match="outside"):
        replay.backfill(closed, "demo", tmp_path, closed / "other")
    (closed / "developer/comparison.json").write_text('[{"instance":"demo"}]')
    with pytest.raises(ValueError, match="already"):
        replay.backfill(closed, "demo", tmp_path, tmp_path / "other")
    (closed / "results.json").write_text('{"machine_stage":"pending"}')
    with pytest.raises(ValueError, match="closed"):
        replay.backfill(closed, "demo", tmp_path, tmp_path / "other")
