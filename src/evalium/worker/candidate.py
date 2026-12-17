"""Load a submitted unittest and attribute its failures to the test body."""

from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
import unittest

from ..failure_paths import (causal_product_exception, exception_fields, normalize_temp_paths,
                             production_frames, setup_or_runtime_error)
from .assertion_evidence import assertion_evidence
from .django_candidate import configure_candidate
from .signed_diagnostic import signed_diagnostic

_ASSERT_EQUAL = unittest.TestCase.assertEqual.__code__


def _type_name(value):
    value_type = type(value)
    module = type.__getattribute__(value_type, "__module__")
    name = type.__getattribute__(value_type, "__qualname__")
    if type(module) is not str or type(name) is not str or len(module) + len(name) >= 160:
        return None
    qualified = module + "." + name
    return qualified if all(part.isidentifier() for part in qualified.split(".")) else None


def _assertion_operands(tb):
    # Read only trusted unittest frames. Never call user code or serialize values.
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code is _ASSERT_EQUAL:
            names = {side + "_type": _type_name(frame.f_locals[operand])
                     for side, operand in (("left", "first"), ("right", "second"))
                     if operand in frame.f_locals}
            return names if len(names) == 2 and all(names.values()) else None
        tb = tb.tb_next
    return None


def load_candidate(path="/candidate.py"):
    spec = importlib.util.spec_from_file_location("test_candidate", path)
    module = importlib.util.module_from_spec(spec)
    # Candidates that set ROOT_URLCONF=__name__ resolve it through sys.modules.
    sys.modules.setdefault("test_candidate", module)
    source = Path(path).read_text(errors="ignore")
    configure_candidate(source)
    spec.loader.exec_module(module)
    return unittest.defaultTestLoader.loadTestsFromModule(module)


class Result(unittest.TestResult):
    def __init__(self, candidate, body_context):
        super().__init__()
        self.body_context = body_context
        self.candidate = str(Path(candidate).resolve())
        self.subtest_counts = Counter()
        self.subtest_failures = []

    def startTest(self, test):
        super().startTest(test)
        self.started = time.time()
        self.test_id = test.id()
        self.body_context.expect(getattr(test, getattr(test, "_testMethodName", ""), None))

    def stopTest(self, test):
        self.body_context.finish()
        super().stopTest(test)

    def addFailure(self, test, err):
        # unittest trims internal frames while recording the failure.
        operands = _assertion_operands(err[2])
        evidence = assertion_evidence(err[1], err[2], self.started)
        if not evidence:
            evidence = signed_diagnostic(err[1], err[2], self.started)
        super().addFailure(test, err)
        self.failure = self.failure_record(test, err, "assertion_failure", operands)
        if self.failure["in_test_body"]:
            self.failure.update(evidence)

    def addError(self, test, err):
        super().addError(test, err)
        self.failure = self.failure_record(test, err, "error")

    def addSubTest(self, test, subtest, err):
        operands = _assertion_operands(err[2]) if err is not None and err[0] is AssertionError else None
        super().addSubTest(test, subtest, err)
        identity = subtest.id()
        self.subtest_counts[identity] += 1
        if err is not None:
            status = "assertion_failure" if err[0] is AssertionError else "error"
            record = self.failure_record(test, err, status, operands)
            record.update(subtest=identity, occurrence=self.subtest_counts[identity], message=str(err[1]))
            self.subtest_failures.append(record)

    def failure_record(self, test, err, status, operands=None):
        frames = traceback.extract_tb(err[2])
        method = getattr(test, "_testMethodName", None)
        test_lines = [f.lineno for f in frames if f.filename == self.candidate and f.name == method]
        in_body = bool(test_lines)
        production = production_frames((frame.filename, frame.lineno, frame.name) for frame in frames)
        record = dict(status=status, test=test.id(), in_test_body=in_body, production_frames=production[-4:],
                      test_line=test_lines[-1] if test_lines else None,
                      causal_product_exception=causal_product_exception(err[1]),
                      detail=self._exc_info_to_string(err, test)[-3500:], **exception_fields(err[1]))
        if in_body and operands:
            record["assertion_operands"] = operands
        if in_body and status == "assertion_failure":
            # Keep the outer call site for replay matching. The independent
            # assertion diagnostic needs the check inside the helper instead.
            site = next(f.lineno for f in reversed(frames) if f.filename == self.candidate)
            if site != record["test_line"]:
                record["assertion_line"] = site
        return record


def _same_product_site(cases):
    first = cases[0]
    frames = first["production_frames"]
    if not frames or frames[-1]["function"] == "<module>":
        return False
    return all(
        case["status"] == "error" and case["production_frames"]
        and case["production_frames"][-1] == frames[-1]
        and not setup_or_runtime_error(case)
        and case["causal_product_exception"] is None
        for case in cases
    )


def _subtest_summary(result, unknown):
    cases = result.subtest_failures
    if (hasattr(result, "failure") or any(not c["in_test_body"] for c in cases)
            or len(result.errors) + len(result.failures) != len(cases)):
        return unknown
    if result.errors:
        # A single product site must represent every failing subtest, never just
        # the first of several unrelated failures or a setup exception.
        if result.failures or not _same_product_site(cases):
            return unknown
    elif any(c["status"] != "assertion_failure" for c in cases):
        return unknown
    keys = sorted((c["subtest"], c["occurrence"], c["test_line"], c["message"]) for c in cases)
    identities = [(normalize_temp_paths(case["subtest"]), case["occurrence"],
                   case["test_line"], case["failure_fingerprint"]) for case in cases]
    if result.errors:
        # Different inputs may cause different error types at the same
        # product site. Bind each type to its own case before sorting.
        normalized = ("product-subtest-v1", cases[0]["production_frames"][-1],
                      sorted(identity + (case["exception_type"],)
                             for identity, case in zip(identities, cases)))
    else:
        normalized = sorted(identities)
    digest = sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()
    # Store one readable representative trace and the exact identity of all
    # failures. Replay matching compares the digest across base/variant runs.
    failure = cases[0].copy()
    if result.errors:
        failure["subtest_exception_types"] = sorted({c["exception_type"] for c in cases})
    if any(case.get("wrapped_call_error") for case in cases):
        failure["wrapped_call_error"] = "unexpected_keyword"
    failure.pop("assertion_line", None)  # A representative may cover multiple checks.
    lines = {case["test_line"] for case in cases}
    failure.update(test_line=next(iter(lines)) if len(lines) == 1 else None,
                   subtest_failure_digest=digest, subtest_failure_count=len(keys),
                   subtest_failures=[{"id": key[0], "occurrence": key[1], "line": key[2],
                                      "message": key[3][-500:]} for key in keys[:8]])
    return failure


def run_suite(suite, candidate, body_context, *, diagnose=False):
    if suite.countTestCases() != 1:
        return {"status": "invalid_test_count"}
    result = Result(candidate, body_context)
    suite.run(result)
    unknown = {"status": "nonstandard_outcome"}
    if diagnose and result.testsRun == 0 and len(result.errors) == 1 and hasattr(result, "failure"):
        return dict(result.failure, status="fixture_error")
    if result.skipped or result.expectedFailures or result.unexpectedSuccesses or result.testsRun != 1:
        return unknown
    if result.subtest_failures:
        return _subtest_summary(result, unknown)
    if result.errors or result.failures:
        if hasattr(result, "failure") and len(result.errors) + len(result.failures) == 1:
            return result.failure
        return unknown
    return {"status": "passed", "test": result.test_id}
