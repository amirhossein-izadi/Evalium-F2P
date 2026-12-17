"""A product error only calibrates a panel if it reproduces the base defect."""

from copy import deepcopy

import pytest

from evalium.discrimination.outcomes import outcome, variant_outcome, witness_outcome
from evalium.discrimination.scoring import score_panel


def _case():
    error = {"test": "w", "status": "error", "revision": "head", "in_test_body": True,
             "exception": "TypeError", "exception_type": "builtins.TypeError", "test_line": 8,
             "failure_fingerprint": "a" * 64, "causal_product_exception": None,
             "production_frames": [{"path": "lib.py", "function": "run", "line": 42}]}
    witness = [deepcopy(error) for _ in range(3)]
    base = [dict(deepcopy(error), revision="base") for _ in range(3)]
    head = [dict(test="w", status="passed", revision="head") for _ in range(3)]
    reference = dict(failure_kind="product_exception", stable_flip=True, behavioral_candidate=True,
                     observations=base + head, p2p={"passed": True})
    return witness, reference


def test_direct_product_error_requires_reference_and_exact_site():
    rows, reference = _case()
    assert outcome(rows, "w") == "inconclusive"
    assert witness_outcome(rows, "w", reference) == "rejected"
    candidate = [dict(r, test="t", test_line=25) for r in rows]
    assert variant_outcome(candidate, "t", rows) == "rejected"
    candidate[-1]["test_line"] = 26
    assert variant_outcome(candidate, "t", rows) == "inconclusive"
    for r in candidate:
        r.update(test_line=25, failure_fingerprint="b" * 64)
    assert variant_outcome(candidate, "t", rows) == "inconclusive"


@pytest.mark.parametrize("change", [
    {"status": "load_error"}, {"in_test_body": False}, {"test_line": 9}, {"revision": "base"},
    {"test": "other"}, {"failure_fingerprint": "a" * 63}, {"failure_fingerprint": "b" * 64},
    {"exception_type": "thirdparty.TypeError"}, {"production_frames": []},
    {"production_frames": [dict(path="lib.py", function="run", line=44)]},
    {"causal_product_exception": {"exception": "ValueError"}}, {"subtest_failure_count": 1},
])
def test_mismatched_or_unstable_product_error_never_counts(change):
    rows, reference = _case()
    rows[0].update(change)
    assert witness_outcome(rows, "w", reference) == "inconclusive"
    for r in rows:
        r.update(change)
    assert witness_outcome(rows, "w", reference) == "inconclusive"


def test_raw_head_and_base_runs_required_even_with_positive_label():
    rows, reference = _case()
    for change in (dict(stable_flip=False), dict(failure_kind="unattributed_exception"),
                   dict(p2p={"passed": False}), dict(observations=reference["observations"][:-1])):
        assert witness_outcome(rows, "w", dict(reference, **change)) == "inconclusive"
    for index in (0, 4):
        ref = deepcopy(reference)
        ref["observations"][index]["status"] = "timeout"
        assert witness_outcome(rows, "w", ref) == "inconclusive"


def test_regrade_rechecks_witness_and_veto():
    rows, reference = _case()
    passed = reference["observations"][-3:]
    partial = dict(id="a", role="partial_fix", status="calibrated", preexisting_panel={"status": "passed"},
                   witness=rows)
    control = dict(partial, id="b", role="accepted_control", witness=passed)
    report = dict(witness_reference=reference, candidates=[], variants=[partial, control])
    assert score_panel(report)["status"] == "complete"
    assert partial["calibration_basis"] == "reproduced_base_product_exception"
    partial["confirmation"] = control["confirmation"] = passed
    report.update(confirmation_reference=reference, confirmation_sha256="d" * 64)
    assert score_panel(report)["status"] == "incomplete_panel"
    assert partial["status"] == "disputed"


def test_wrapped_witness_cannot_validate_varying_product_subtests():
    errors, _ = _case()
    witness = [dict(e, status="assertion_failure", exception="AssertionError",
                    causal_product_exception=dict(exception="TypeError",
                                                  frame=e["production_frames"][-1])) for e in errors]
    for e in errors:
        e.update(subtest_failure_count=2, subtest_failure_digest="c" * 64,
                 subtest_exception_types=["builtins.TypeError"])
    assert variant_outcome(errors, "w", witness) == "rejected"
    errors[-1]["subtest_failure_digest"] = "d" * 64
    assert variant_outcome(errors, "w", witness) == "inconclusive"
