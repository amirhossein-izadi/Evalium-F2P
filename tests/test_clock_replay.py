"""Clock replay is an additional exact comparison, not a looser message regex."""

import base64
from copy import deepcopy
from hashlib import sha256
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

from evalium.discrimination.outcomes import outcome
from evalium.sandbox import Sandbox, reference_verdict
from evalium.worker.candidate import run_suite
from evalium.worker.coverage_metrics import TestBodyContext as BodyContext
from evalium.worker.observe import observe

NOW = 1750000000


def failure(second, *, payload="data", salt=b"", predicate="delimiter", offset=0, prefix="failed"):
    class Sample(unittest.TestCase):
        def test_case(self):
            value = f"{payload}:{int(time.time()) + offset}"
            tag = sha256(value.encode() + salt).digest()
            wire = value + ":" + base64.urlsafe_b64encode(tag).decode().rstrip("=")
            if predicate == "delimiter":
                self.assertNotIn(":", wire)
            elif predicate == "custom":
                self.assertNotIn(":", wire, "extra")
            elif predicate == "fake":
                self.fail(f"{prefix} {wire!r}")
            elif predicate == "equality":
                self.assertEqual(wire, "")
            else:
                try:
                    base64.b64decode(wire.encode(), validate=True)
                except ValueError:
                    if predicate == "other":
                        wire = "other" + wire
                    self.fail(f"{prefix} {wire!r}")

    with patch("time.time", lambda: second):
        result = run_suite(unittest.TestSuite([Sample("test_case")]), __file__, BodyContext())
    assert result["status"] == "assertion_failure"
    return dict(result, revision="base")


def verify(rows, replay):
    events = iter(e for row in rows for e in (row, {"test": row["test"], "revision": "head", "status": "passed"}))

    def replay_base(side, candidate, mode, *, trace_panel):
        assert (side, candidate, mode) == ("base", b"sample", "confirm_clock")
        second = trace_panel["second"]
        return dict(replay(second), replayed_second=second)

    box = SimpleNamespace(observe=lambda *_: next(events), case=SimpleNamespace(instance=None), _observe=replay_base)
    return Sandbox.verify(box, b"sample", len(rows))


@pytest.mark.parametrize("predicate", ["delimiter", "decoder"])
def test_exact_control_for_each_second_and_revalidation(predicate):
    def run(t):
        return failure(t, predicate=predicate)

    rows = [run(NOW), run(NOW), run(NOW + 2)]
    result = verify(rows, run)
    assert result["behavioral_candidate"]
    assert result["stability_evidence"] == {"scope": "clock-replay-v1", "distinct_messages": 2}
    assert len(rows[0]["clock_replays"]) == 2
    assert outcome(rows, rows[0]["test"]) != "rejected"  # variant scoring remains strict
    events = result["observations"]
    assert reference_verdict(events, None)["stable_flip"]
    for mutation in ("missing", "digest", "timeout", "wrong_test", "head_failure", "site"):
        edited = deepcopy(events)
        receipts = edited[0]["clock_replays"]
        if mutation == "missing":
            receipts.pop()
        elif mutation == "digest":
            edited[-2]["failure_fingerprint"] = "f" * 64
        elif mutation == "timeout":
            receipts[0]["status"] = "timeout"
        elif mutation == "wrong_test":
            receipts[0]["identity"]["test"] = "other"
        elif mutation == "head_failure":
            edited[-1]["status"] = "error"
        else:
            edited[0]["test_line"] += 1
        assert not reference_verdict(edited, None)["stable_flip"]


@pytest.mark.parametrize("changes", [
    {"payload": "other"}, {"offset": -120}, {"predicate": "fake"},
    {"predicate": "custom"}, {"predicate": "other"}, {"predicate": "equality"},
    {"predicate": "decoder", "prefix": "new error"},
])
def test_no_confirmation_for_changed_or_unproven_predicates(changes):
    first = failure(NOW, predicate="decoder" if "prefix" in changes else "delimiter")
    result = verify([first, failure(NOW + 1, **changes)], lambda _: pytest.fail("unexpected replay"))
    assert not result["stable_flip"]


def test_same_second_disagreement_and_random_tag_remain_unstable():
    rows = [failure(NOW), failure(NOW, salt=b"new"), failure(NOW + 1)]
    assert not verify(rows, lambda _: pytest.fail("conflicting messages"))["stable_flip"]
    for replay in (lambda t: failure(t, salt=b"different"), lambda t: {"status": "timeout"},
                   lambda t: {"status": "passed"}, lambda t: failure(NOW)):
        score = verify([failure(NOW), failure(NOW + 1)], replay)
        assert score["instability_reason"] == "failure_message_identity_changed"
        assert not score["behavioral_candidate"]


def test_worker_uses_requested_second_only_in_confirmation(tmp_path):
    path = tmp_path / "sample.py"
    path.write_text("import time, unittest\nclass Clock(unittest.TestCase):\n"
                    "    def test_time(self): self.assertEqual(time.time(), 1750000000)\n")
    clock = time.time
    with patch.dict("sys.modules"):
        result = observe("confirm_clock", {"second": NOW}, {}, candidate=str(path))
        assert result["status"] == "passed" and result["replayed_second"] == NOW
        assert time.time is clock
        assert observe("candidate", [], {}, candidate=str(path))["status"] == "assertion_failure"
