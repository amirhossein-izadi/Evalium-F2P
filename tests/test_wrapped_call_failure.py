import unittest

import pytest

from evalium.failure_paths import exception_fields
from evalium.sandbox import classify_base_failure, reference_verdict


def _old_api():
    pass


def _observation(mode):
    try:
        try:
            if mode == "inner":
                def accepts(**kwargs):
                    _old_api(**kwargs)
                accepts(new=True)
            _old_api(new=True)
        except TypeError as exc:
            if mode == "chain":
                raise AssertionError("unsupported") from exc
            if mode == "suppressed":
                raise AssertionError(str(exc)) from None
            if mode == "unrelated":
                raise AssertionError("other check")
            unittest.TestCase().fail("expected support: %s" % exc)
    except AssertionError as error:
        return dict(revision="base", status="assertion_failure", in_test_body=True,
                    **exception_fields(error))


@pytest.mark.parametrize("mode", ["chain", "fail"])
def test_explicitly_wrapped_binding_error_cannot_gain_behavioral_credit(mode):
    base = _observation(mode)
    score = reference_verdict([base, {"revision": "head", "status": "passed"}] * 3, None)
    assert base["wrapped_call_error"] == "unexpected_keyword"
    assert score["stable_flip"] and not score["behavioral_candidate"]
    assert score["failure_kind"] == "unattributed_exception"


@pytest.mark.parametrize("mode", ["inner", "suppressed", "unrelated"])
def test_do_not_infer_binding_failure_without_direct_visible_evidence(mode):
    row = _observation(mode)
    assert "wrapped_call_error" not in row
    assert classify_base_failure(row, None) == "assertion_in_test"
