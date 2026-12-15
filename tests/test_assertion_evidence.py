"""Replay stability must come from live assertion operands, never traceback text."""

from datetime import date
from email.utils import formatdate
from itertools import permutations
from types import SimpleNamespace
import unittest

import pytest

from evalium.developer_selectors import selector_observations
from evalium.discrimination.outcomes import outcome
from evalium.native_runner.unittest_results import UnittestResults
from evalium.sandbox import reference_verdict
from evalium.worker import assertion_evidence, candidate
from evalium.worker.coverage_metrics import TestBodyContext as BodyContext

NOW = 1750000000


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(candidate, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(assertion_evidence, "time", lambda: NOW + 2)


def observe(check):
    class Sample(unittest.TestCase):
        def test_sample(self):
            check(self)

    suite = unittest.TestSuite([Sample("test_sample")])
    return candidate.run_suite(suite, __file__, BodyContext())


def score(*failures):
    events = []
    for failure in failures:
        events.extend([dict(failure, revision="base"),
                       dict(test=failure["test"], status="passed", revision="head")])
    return reference_verdict(events, None)


def inconsistent(a, b):
    assert not score(a, b, a)["stable_flip"]
    assert outcome([a, b, a], a["test"]) == "inconclusive"


def response(second=NOW, *, body=b"private", member=b"private", extra=b"", status=b"200 OK",
             stamp=None, msg=None):
    field = formatdate(second, usegmt=True).encode() if stamp is None else stamp
    wire = b"HTTP/1.1 " + status + b"\r\nDate: " + field + b"\r\n" + extra + b"\r\n" + body
    return observe(lambda case: case.assertNotIn(member, wire, msg))


def test_header_clock_is_not_the_body_but_preserve_full_message_hash():
    first, later = response(), response(NOW + 2)
    assert first["failure_fingerprint"] != later["failure_fingerprint"]
    assert first["assertion_fingerprint"] == later["assertion_fingerprint"]
    verdict = score(first, later, first)
    assert verdict["behavioral_candidate"]
    assert verdict["stability_evidence"] == {"scope": "http-body-v1", "distinct_messages": 2}
    assert outcome([first, later], first["test"]) == "rejected"
    inconsistent(first, {k: v for k, v in later.items() if not k.startswith("assertion_")})


@pytest.mark.parametrize("changes", [
    {"status": b"201 Created"}, {"extra": b"X-Id: changed\r\n"}, {"member": b"priv"},
    {"body": b"private!"}, {"body": b"private " + formatdate(NOW, usegmt=True).encode()},
    {"extra": b"Date: also\r\n"}, {"stamp": b"not a date"}, {"second": NOW - 1},
    {"second": NOW + 3}, {"msg": "check A"}, {"member": b"Date:"}, {"member": b""},
])
def test_never_erase_semantic_or_unproven_variation(changes):
    inconsistent(response(), response(**changes))


def test_no_clock_rule_for_date_target_or_body_timestamps():
    for needle in (b"Date:", b"GMT", b""):
        first = response(member=needle, body=needle)
        assert "assertion_scope" not in first
        inconsistent(first, response(NOW + 1, member=needle, body=needle))
    a, b = (response(body=b"private " + formatdate(n, usegmt=True).encode()) for n in (NOW, NOW + 1))
    inconsistent(a, b)


def compare(left, right):
    return observe(lambda case: case.assertEqual(left, right))


def test_real_unordered_diffs_retain_all_members_and_direction():
    # Hash collisions yield different iteration orders within one Python process.
    failures = [compare({0, date(2020, 1, 1)}, set(seq) | {date(2020, 1, 1)})
                for seq in permutations((8, 16, 24))]
    assert len({f["failure_fingerprint"] for f in failures}) > 1
    assert score(*failures)["behavioral_candidate"]
    assert len({f["assertion_fingerprint"] for f in failures}) == 1
    first = compare({1, 2}, {2, 3})
    for left, right in [({1, 4}, {4, 3}), ({2, 3}, {1, 2}), ({1, 2}, {2, 5}),
                        ({True, 2}, {2, 3}), (frozenset({1, 2}), frozenset({2, 3}))]:
        inconsistent(first, compare(left, right))


def test_user_repr_and_lookalike_strings_do_not_get_special_handling():
    class Other:
        def __repr__(self):
            return "same"

    assert "assertion_scope" not in compare({Other()}, set())
    for pair in (("value 1", "value 2"), ("data:abcd:1", "data:abcd:2"),
                 ("Items in the first set but not the second:\n1\n2",
                  "Items in the first set but not the second:\n2\n1")):
        a, b = [observe(lambda case: case.fail(s)) for s in pair]
        assert "assertion_scope" not in a
        inconsistent(a, b)


def test_custom_diagnostic_notes_subtests_and_causes_remain_strict():
    def check(case, label, mode):
        if mode == "chained":
            try:
                raise ValueError(label)
            except ValueError:
                case.assertEqual({1}, {2})
        if mode == "note":
            try:
                case.assertEqual({1}, {2})
            except AssertionError as error:
                error.add_note(label)
                raise
        else:
            case.assertEqual({1}, {2}, msg=label)

    for mode in ("chained", "note", "custom"):
        a, b = [observe(lambda case: check(case, label, mode)) for label in ("a", "b")]
        assert "assertion_scope" not in a
        inconsistent(a, b)

    def subtest(label):
        class Sample(unittest.TestCase):
            def test_sample(self):
                with self.subTest(label=label):
                    self.assertSetEqual({1}, {2})

        suite = unittest.TestSuite([Sample("test_sample")])
        return candidate.run_suite(suite, __file__, BodyContext())

    a, b = subtest("a"), subtest("b")
    assert "assertion_scope" not in a
    inconsistent(a, b)


def test_invalid_evidence_and_alternating_failures_are_not_stable():
    a = response()
    for change in (dict(test="other"), dict(test_line=42), dict(status="passed"),
                   dict(exception_type="other.AssertionError"), dict(status="error"), dict(in_test_body=False),
                   dict(assertion_scope="unknown"), dict(failure_fingerprint=""), dict(assertion_fingerprint=None)):
        inconsistent(a, {**a, **change})
    events = score(a, a, a)["observations"]
    events[-1]["status"] = "assertion_failure"
    assert not reference_verdict(events, None)["stable_flip"]


def test_native_unittest_also_records_evidence_before_unittest_trims_frames():
    class Native(unittest.TestCase):
        def test_sample(self):
            self.assertSetEqual({1, 2}, {3, 4})

    t = Native("test_sample")
    result = UnittestResults({"selector": t.id()}, BodyContext())
    t.run(result.bind(unittest.TestResult()))
    event, = selector_observations([dict(result.observation(SimpleNamespace(returncode=1)), revision="base")],
                                   "selector")
    assert event["assertion_scope"] == "unordered-set-v1"
    assert score(event, event)["behavioral_candidate"]
