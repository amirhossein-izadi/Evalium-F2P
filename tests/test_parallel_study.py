"""Check that concurrency changes scheduling only, never comparison provenance."""

import json
from contextvars import ContextVar
from threading import Barrier

import pytest

from evalium import study


def test_concurrent_comparisons_keep_context_and_order():
    current = ContextVar("parent")
    current.set("trace")
    ready = Barrier(2)

    def work(value):
        assert current.get() == "trace"
        current.set(value)
        ready.wait(timeout=3)
        return current.get()

    assert list(study._ordered_comparisons(work, [2, 1], 2)) == [2, 1]
    assert current.get() == "trace"


def test_worker_failure_is_not_a_partial_success():
    def work(value):
        if value == 1:
            raise RuntimeError("failed sandbox")
        return value

    with pytest.raises(RuntimeError, match="failed sandbox"):
        list(study._ordered_comparisons(work, [0, 1, 2], 2))


def test_serial_and_parallel_comparisons_publish_identical_groups(tmp_path, monkeypatch):
    parquet = pytest.importorskip("pyarrow.parquet")
    import pyarrow

    dataset = tmp_path / "cases.parquet"
    parquet.write_table(pyarrow.table({"instance_id": ["B", "A"], "test_patch": ["b", "a"],
                                       "FAIL_TO_PASS": ["[]", "[]"]}), dataset)
    monkeypatch.setattr(study, "VERIFIED_PARQUET_SHA256", study.sha(dataset.read_bytes()))
    rows = [{"instance": pr, "arm": arm} for arm in ("baseline", "guided") for pr in ("A", "B")]
    monkeypatch.setattr(study, "read_frozen", lambda path: rows)

    def compare(frozen, assigned, original, cache, image, official):
        assert all(row["instance"] == original["instance_id"] for row in assigned)
        assert [row["arm"] for row in assigned] == ["baseline", "guided"]
        return [{"instance": original["instance_id"], "patch": original["test_patch"]}]

    monkeypatch.setattr(study, "_compare_original", compare)
    for jobs in [1, 2]:
        output = tmp_path / str(jobs)
        study.compare_developer(tmp_path, dataset, output, tmp_path, "", jobs=jobs)
        assert json.loads((output / "comparison.json").read_text()) == [
            {"instance": "B", "patch": "b"}, {"instance": "A", "patch": "a"}]
        assert not (output / "comparison.pending").exists()
    assert (tmp_path / "1/comparison.json").read_bytes() == (tmp_path / "2/comparison.json").read_bytes()
