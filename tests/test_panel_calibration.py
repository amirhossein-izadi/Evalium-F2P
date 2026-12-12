"""Post-freeze diagnostics must not upgrade a semantic or executable verdict."""

import pytest

from evalium.discrimination.calibration import _profiles


def evidence():
    panel = {"instance": "demo", "base_commit": "base", "production_patch_sha256": "patch",
             "image_id": "image", "variants": [
                 {"id": "wrong", "role": "partial_fix", "status": "calibrated"},
                 {"id": "right", "role": "accepted_control", "status": "calibrated"},
                 {"id": "bad", "role": "partial_fix", "status": "calibration_failed"}],
             "candidates": []}
    frozen = {}
    for digest in ("a", "b"):
        entry = {"instance": "demo", "candidate_sha256": digest}
        frozen[digest] = entry, {"image_id": "image", "base_commit": "base", "patch_sha256": "patch"}
        panel["candidates"].append(dict(entry, report_sha256=digest, reference_eligible=True,
                                         variants={"wrong": {"outcome": "rejected"},
                                                   "right": {"outcome": "accepted"}}))
    return panel, frozen, {"a": "rejected", "b": "accepted"}


def test_reports_contradictions_without_changing_ballot():
    panel, frozen, decisions = evidence()
    a, b = _profiles(panel, frozen, decisions)
    assert a["measured_outcomes"] == b["measured_outcomes"]
    assert a["review_flags"] == ["rejected_despite_passing_measured_panel"]
    assert not b["review_flags"]
    panel["candidates"][1]["variants"]["wrong"]["outcome"] = "accepted"
    panel["candidates"][1]["variants"]["right"]["outcome"] = "rejected"
    b = _profiles(panel, frozen, decisions)[1]
    assert b["review_flags"] == ["accepted_with_surviving_partial", "accepted_but_rejects_control"]
    assert decisions == {"a": "rejected", "b": "accepted"}


@pytest.mark.parametrize("field", ["base_commit", "patch_sha256", "image_id"])
def test_rejects_cross_run_panel(field):
    panel, frozen, decisions = evidence()
    frozen["b"][1][field] = "different"
    with pytest.raises(ValueError, match="disagree"):
        _profiles(panel, frozen, decisions)


def test_duplicate_arms_are_one_and_disagreement_is_unmeasured():
    panel, frozen, decisions = evidence()
    frozen["b"][0]["candidate_sha256"] = panel["candidates"][1]["candidate_sha256"] = "a"
    row, = _profiles(panel, frozen, decisions)
    assert row["copies"] == 2 and row["measured_outcomes"] is None
    assert "duplicate_evidence_disagrees" in row["review_flags"]
    decisions["a"] = "accepted"
    row, = _profiles(panel, frozen, decisions)
    assert row["measured_outcomes"] == {"wrong": "rejected", "right": "accepted"}


def test_no_positive_from_partial_evidence():
    panel, frozen, decisions = evidence()
    panel["candidates"][0]["variants"].pop("right")
    panel["candidates"][1]["reference_eligible"] = None
    assert all(row["review_flags"] == ["insufficient_evidence"]
               for row in _profiles(panel, frozen, decisions))
    panel["candidates"].pop()
    with pytest.raises(ValueError, match="entire"):
        _profiles(panel, frozen, decisions)
