"""Shared outcome classification without access to panel data or replay."""

import re

from ..failure_paths import exception_identity
from ..execution.sandbox import failure_signature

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


def _direct_error(r):
    """Never match a traceback tail, an import, a wrapper or an unqualified error."""
    kind = r.get("exception")
    digest = r.get("failure_fingerprint")
    frames = r.get("production_frames")
    if (r.get("status") != "error" or r.get("in_test_body") is not True
            or kind not in _PRODUCT_ERRORS or r.get("exception_type") != f"builtins.{kind}"
            or r.get("causal_product_exception", True) is not None or r.get("subtest_failure_count")
            or r.get("subtest_failure_digest") or "assertion_scope" in r or "assertion_fingerprint" in r
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or not isinstance(frames, list) or not frames or not isinstance(frames[-1], dict)):
        return None
    frame = frames[-1]
    if (not isinstance(frame.get("path"), str) or not frame["path"]
            or not isinstance(frame.get("function"), str) or frame["function"] in ("", "<module>")
            or type(frame.get("line")) is not int or frame["line"] < 1):
        return None
    return kind, digest, frame["path"], frame["function"], frame["line"]


def _repeated_error(rows, test, revision):
    if len(rows) != PANEL_REPEATS or not test:
        return None
    line = rows[0].get("test_line")
    if type(line) is not int or line < 1:
        return None
    signature = _direct_error(rows[0])
    if signature and all(r.get("test") == test and r.get("test_line") == line
                         and r.get("revision") == revision and _direct_error(r) == signature for r in rows):
        return line, signature
    return None


def witness_outcome(observations, expected_test, reference):
    """A partial fix may reproduce the exact uncaught product error on base."""
    strict = outcome(observations, expected_test)
    if (strict != "inconclusive" or reference.get("failure_kind") != "product_exception"
            or not reference.get("stable_flip") or not reference.get("behavioral_candidate")
            or not reference.get("p2p", {}).get("passed")):
        return strict
    rows = reference.get("observations", [])
    base = [r for r in rows if r.get("revision") == "base"]
    passed = [r for r in rows if r.get("revision") == "head"
              and r.get("test") == expected_test and r.get("status") == "passed"]
    if len(rows) != 2 * PANEL_REPEATS or len(passed) != PANEL_REPEATS:
        return strict
    original = _repeated_error(base, expected_test, "base")
    if original and original == _repeated_error(observations, expected_test, "head"):
        return "rejected"
    return strict


def variant_outcome(observations, expected_test, witness):
    strict = outcome(observations, expected_test)
    if strict != "inconclusive" or len(observations) < 2 or len(witness) < 2 or not expected_test:
        return strict
    if any(o.get("test") != expected_test for o in observations):
        return strict
    # Only used after witness calibration. The candidate has its own test line.
    direct = _repeated_error(witness, witness[0].get("test"), "head")
    if direct:
        candidate = _repeated_error(observations, expected_test, "head")
        return "rejected" if candidate and candidate[1] == direct[1] else strict
    if any(o.get("subtest_failure_count") for o in observations):
        # Matching the witness site alone cannot establish that the same
        # subcases failed on every run.
        signatures = {failure_signature(o) for o in observations}
        if (len(signatures) != 1 or not all(o.get("subtest_failure_digest") for o in observations)
                or any(len(o.get("subtest_exception_types", [])) != 1 for o in observations)):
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
