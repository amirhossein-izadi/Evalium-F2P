"""Observe exact unittest test IDs without interpreting verbose output."""

from collections import Counter
from hashlib import sha256
import json
from time import time
import traceback
import unittest
from unittest.mock import patch

from ..failure_paths import causal_product_exception, exception_fields, normalize_temp_paths, production_frames
from ..worker.assertion_evidence import assertion_evidence


def _observe_first(original, observe):
    def wrapper(*args, **kwargs):
        observe(*args, **kwargs)
        return original(*args, **kwargs)
    return wrapper


class UnittestResults:
    def __init__(self, selectors, body_context):
        self.by_id = {label: selector for selector, label in selectors.items()}
        self.body_context = body_context
        self.calls = {}
        self.failures = {}
        self.errors = set()
        self.skipped_subtests = Counter()
        self.active = None
        self.invalid = False

    def bind(self, result):
        handlers = {
            "startTest": self.start, "stopTest": self.stop,
            "addSuccess": self.passed, "addFailure": self.failed, "addError": self.failed,
            "addSkip": self.skipped, "addExpectedFailure": self.nonstandard,
            "addUnexpectedSuccess": self.nonstandard, "addSubTest": self.subtest,
        }
        for name, callback in handlers.items():
            setattr(result, name, _observe_first(getattr(result, name), callback))
        return result

    def start(self, test):
        selector = self.by_id.get(test.id())
        if selector is None or selector in self.calls or self.active is not None:
            self.invalid = True
            return
        method = getattr(test, getattr(test, "_testMethodName", ""), None)
        self.started = time()
        self.active = selector
        self.body_context.expect(method)
        self.code = self.body_context.code
        self.subtests = Counter()
        self.other_failure = False
        self.invalid_subtest = False

    def stop(self, test):
        if self.active is None or self.active != self.by_id.get(test.id()):
            self.invalid = True
            return
        if self.active not in self.calls:
            if self.skipped_subtests[self.active]:
                self.calls[self.active] = "subtest_skipped"
            else:
                self.invalid = True
        failure = self.failures.get(self.active)
        if self.subtests and (self.other_failure or self.invalid_subtest):
            self.calls[self.active] = "nonstandard_outcome"
        elif failure is not None and self.subtests:
            payload = sorted((*key, count) for key, count in self.subtests.items())
            failure["subtest_failure_digest"] = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
            failure["subtest_failure_count"] = sum(self.subtests.values())
        self.active = None
        self.body_context.finish()

    def _status(self, test, value):
        selector = self.by_id.get(test.id())
        if selector is None or selector != self.active:
            self.invalid = True
            return
        if selector not in self.calls:
            self.calls[selector] = value

    def passed(self, test):
        self._status(test, "passed")

    def skipped(self, test, reason):
        parent = getattr(test, "test_case", None)
        if parent is None:
            self._status(test, "skipped")
        elif self.active is not None and self.by_id.get(parent.id()) == self.active:
            self.skipped_subtests[self.active] += 1
        else:
            self.invalid = True

    def nonstandard(self, test, *args):
        self._status(test, "nonstandard_outcome")

    def failed(self, test, err):
        self.other_failure = True
        evidence = self._failure(test, err)
        if evidence and evidence["in_test_body"]:
            evidence.update(assertion_evidence(err[1], err[2], self.started))

    def _failure(self, test, err):
        if self.active is None or self.active != self.by_id.get(test.id()):
            self.invalid = True
            return
        _, value, tb = err
        body_line = None
        descendants = []
        while tb is not None:
            frame = tb.tb_frame.f_code
            if frame is self.code:
                body_line = tb.tb_lineno
                descendants.clear()
            elif body_line is not None:
                descendants.append((frame.co_filename, tb.tb_lineno, frame.co_name))
            tb = tb.tb_next
        if body_line is None:
            self.errors.add(self.active)
        detail = "".join(traceback.format_exception(*err))
        message = str(value)
        evidence = {
            "in_test_body": body_line is not None, "test_line": body_line,
            **exception_fields(value),
            "production_frames": production_frames(descendants),
            "causal_product_exception": causal_product_exception(value),
            "detail": detail[-3500:], "message": message[-1200:],
        }
        self.calls[self.active] = "error" if self.active in self.errors else "failed"
        self.failures.setdefault(self.active, evidence)
        return evidence

    def subtest(self, test, subtest, err):
        if err is not None:
            evidence = self._failure(test, err)
            if evidence is not None:
                if evidence["exception"] != "AssertionError" or not evidence["in_test_body"]:
                    self.invalid_subtest = True
                key = (normalize_temp_paths(subtest.id()), evidence["test_line"] or -1,
                       evidence["exception_type"], evidence["failure_fingerprint"])
                self.subtests[key] += 1

    def observation(self, process):
        code = process.returncode
        failures = any(status in {"error", "failed", "nonstandard_outcome"} for status in self.calls.values())
        if (self.invalid or self.active is not None or set(self.calls) != set(self.by_id.values())
                or code not in (0, 1) or (bool(code) != failures and "nonstandard_outcome" not in self.calls.values())):
            return {"status": "incomplete_runner_evidence", "exit_code": code, "coverage_measured": False,
                    "detail": process.stdout[-4000:]}
        passed = not self.skipped_subtests and all(s == "passed" for s in self.calls.values())
        return {"status": "passed" if passed else "panel_failure",
                "exit_code": code, "calls": self.calls, "call_failures": self.failures,
                "skipped_subtests": dict(self.skipped_subtests),
                "failure_details": {selector: failure["detail"] for selector, failure in self.failures.items()},
                "setup_or_teardown_errors": sorted(self.errors)}


def run_unittest_panel(panel, body_context, execute):
    """Keep the project's native setup and observe its standard runner callbacks."""
    reporter = UnittestResults(panel["unittest_selectors"], body_context)
    make_result = unittest.TextTestRunner._makeResult

    def observed(runner):
        return reporter.bind(make_result(runner))

    with patch.object(unittest.TextTestRunner, "_makeResult", observed):
        process = execute()
    return reporter.observation(process)
