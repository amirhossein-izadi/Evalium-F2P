"""Classify repeated test outcomes and attribute product failures."""

import re

from ..failure_paths import exception_identity
from ..sandbox import failure_signature

PANEL_REPEATS = 3


def outcome(observations, expected_test):
    """Only repeatable failures inside the assertion-bearing test count here."""
    if len(observations) < 2 or not expected_test or any(r.get("test") != expected_test for r in observations):
        return "inconclusive"
    if all(r["status"] == "passed" for r in observations):
        return "accepted"
    signatures = set()
    for r in observations:
        if (r["status"] != "assertion_failure" or r.get("exception") != "AssertionError"
                or not r.get("in_test_body")):
            return "inconclusive"
        signature = failure_signature(r)
        if not signature[-1]:
            return "inconclusive"
        signatures.add(signature)
    return "rejected" if len(signatures) == 1 else "inconclusive"


# An uncaught error can violate the same public contract as a witness that
# catches it and then asserts. Match the causal exception, not the wrapper.
_PRODUCT_FRAME = re.compile(r'^  File "/(?:repo|testbed)/([^"]+)", line (\d+), in (.+)$', re.MULTILINE)
_PRODUCT_ERRORS = {"TypeError", "ValueError", "UnicodeDecodeError", "IndexError", "KeyError", "AttributeError"}


def product_exception_signature(observation, *, wrapped=False):
    if not observation.get("in_test_body"):
        return None
    exception = observation.get("exception")
    if wrapped:
        if exception != "AssertionError" or observation.get("subtest_failure_count", 1) > 1:
            return None
        if "causal_product_exception" in observation:
            cause = observation["causal_product_exception"]
            return _site_signature(cause, cause["frame"]) if cause else None
    elif observation.get("status") != "error":
        return None
    elif "causal_product_exception" in observation:
        product = observation.get("production_frames") or []
        return _site_signature(observation, product[-1]) if product else None
    return _legacy_product_exception_signature(observation, wrapped=wrapped)


def _site_signature(observation, frame):
    if observation.get("exception") in _PRODUCT_ERRORS:
        return exception_identity(observation), (frame["path"], str(frame["line"]), frame["function"])
    return None


def _legacy_product_exception_signature(observation, *, wrapped):
    """Retain scores from historical artifacts with only display evidence."""
    trace = observation.get("detail", "")
    if wrapped:
        sections = trace.split("During handling of the above exception, another exception occurred:")
        if len(sections) != 2:
            return None
        trace = sections[0]
    lines = trace.strip().splitlines()
    frames = _PRODUCT_FRAME.findall(trace)
    kind = lines[-1].partition(":")[0] if lines else ""
    if kind not in _PRODUCT_ERRORS or not frames or (not wrapped and kind != observation.get("exception")):
        return None
    path, line, function = frames[-1]
    if not wrapped:
        product = observation.get("production_frames") or []
        if not product or product[-1] != {"path": path, "line": int(line), "function": function}:
            return None
    return exception_identity({"exception": kind} if wrapped else observation), (path, line, function)


def variant_outcome(observations, expected_test, witness):
    strict = outcome(observations, expected_test)
    if strict != "inconclusive" or len(observations) < 2 or len(witness) < 2 or not expected_test:
        return strict
    if any(o.get("test") != expected_test for o in observations):
        return strict
    signatures = {product_exception_signature(o) for o in observations}
    reference = {product_exception_signature(o, wrapped=True) for o in witness}
    if len(signatures) == 1 and None not in signatures and signatures == reference:
        return "rejected"
    return strict


def witness_relation(first, second):
    """Compare only determinate observations. Neither side wins a disagreement."""
    if not {first, second} <= {"accepted", "rejected"}:
        return "inconclusive"
    return "agreed" if first == second else "disputed"
