"""Require exact reproduction of every distinct clock-bearing failure."""

import re


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def _identity(row):
    diagnostic = row.get("signed_diagnostic")
    if (row.get("revision") != "base" or row.get("status") != "assertion_failure"
            or row.get("exception_type") != "builtins.AssertionError"
            or row.get("exception") != "AssertionError" or row.get("in_test_body") is not True
            or not row.get("test") or type(row.get("test_line")) is not int
            or any(key in row for key in ("assertion_scope", "assertion_fingerprint",
                                          "subtest_failure_digest", "wrapped_call_error"))
            or not _digest(row.get("failure_fingerprint"))
            or not isinstance(diagnostic, dict) or not _digest(diagnostic.get("anchor"))
            or not _digest(diagnostic.get("wire")) or type(diagnostic.get("second")) is not int
            or not 0 < diagnostic["second"] < 10**12):
        return None
    return {"test": row["test"], "test_line": row["test_line"],
            "failure_fingerprint": row["failure_fingerprint"], "signed_diagnostic": dict(diagnostic)}


def requests_for(before, after):
    """Called only on a message mismatch with otherwise identical signatures."""
    if len(before) != len(after) or len(before) < 2:
        return {}
    samples = {}
    anchor = None
    for row in before:
        sample = _identity(row)
        if not sample:
            return {}
        diagnostic = sample["signed_diagnostic"]
        second = diagnostic["second"]
        if anchor is not None and anchor != diagnostic["anchor"]:
            return {}
        anchor = diagnostic["anchor"]
        if samples.setdefault(second, sample) != sample:
            return {}  # Differences within a single clock tick remain unstable.
    return samples if len(samples) > 1 else {}


def collect(before, after, observe):
    requests = requests_for(before, after)
    if not requests:
        return
    receipts = []
    for second, expected in requests.items():
        row = observe(second)
        receipt = {"second": row.get("replayed_second"), "status": row.get("status"),
                   "identity": _identity(row), "seconds": row.get("seconds")}
        receipts.append(receipt)
        if receipt["second"] != second or receipt["identity"] != expected:
            break
    before[0]["clock_replays"] = receipts


def confirmed(before, after):
    receipts = before[0].get("clock_replays")
    if not isinstance(receipts, list) or not receipts:
        return False
    requests = requests_for(before, after)
    return len(requests) == len(receipts) and all(
        isinstance(r, dict) and r.get("status") == "assertion_failure"
        and r.get("second") == second and r.get("identity") == sample
        for r, (second, sample) in zip(receipts, requests.items())
    )
