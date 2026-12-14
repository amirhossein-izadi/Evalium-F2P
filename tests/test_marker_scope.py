import json
from unittest.mock import patch

import pytest

from evalium.leakage import audit_experiment


def audit(tmp_path, rows, *, compare=True, evidence=None, **kwargs):
    def write(name, doc):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc))

    write("experiment.json", {"instances": ["a", "b"], "compare_originals": compare})
    if rows is not None:
        write("developer/comparison.json", rows)
    for pr, text in (evidence or {"a": "ok", "b": "ok"}).items():
        write(f"models/m/{pr}/draft/screening.json", {"text": text})
    with patch("evalium.leakage.audit._inventory", return_value=[]):
        return audit_experiment(tmp_path, **kwargs)


A = {"instance": "a", "developer_tests": ["a.py::test_private"]}
B = {"instance": "b", "developer_tests": ["b.py::test_private"]}


@pytest.mark.parametrize("rows", [[A], [A, {"instance": "b", "developer_tests": []}], [A, A], None])
def test_one_pr_never_proves_coverage_for_another(tmp_path, rows):
    report = audit(tmp_path, rows)
    assert report["status"] == "insufficient_evidence"
    assert not report["developer_markers_checked"]
    assert report["developer_scope"]["b"]["status"] == "insufficient_evidence"


def test_no_cross_pr_marker_or_credit(tmp_path):
    report = audit(tmp_path, [A, B], evidence={"a": "b.py::test_private", "b": "b.py::test_private"})
    assert report["developer_markers_checked"]
    assert report["status"] == "findings"
    assert [hit["instance"] for hit in report["hits"]] == ["b"]
    assert report["developer_scope"]["a"]["status"] == "checked"


def test_explicit_generator_only_run_declares_its_scope(tmp_path):
    report = audit(tmp_path, None, compare=False)
    assert report["status"] == "clean"
    assert not report["developer_markers_checked"]
    assert all(row["status"] == "not_applicable" for row in report["developer_scope"].values())


def test_absent_artifacts_and_failed_seals_cannot_receive_credit(tmp_path):
    report = audit(tmp_path, [A, B], evidence={"a": "ok"})
    assert report["status"] == "insufficient_evidence"
    assert not report["developer_markers_checked"]
    failed = audit(tmp_path, [A, B], developer_dataset=tmp_path / "missing")
    assert failed["status"] == "insufficient_evidence"
    assert not failed["developer_markers_checked"]
