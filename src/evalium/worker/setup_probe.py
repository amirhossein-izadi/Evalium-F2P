"""Isolated unittest discovery and fixture check. Never a scoring observation."""

import inspect
from pathlib import Path
import traceback
import unittest

from .candidate import load_candidate


def _leaves(suite):
    if isinstance(suite, unittest.TestSuite):
        for child in suite:
            yield from _leaves(child)
    else:
        yield suite


def _location(tb, candidate):
    frames = traceback.extract_tb(tb)
    sites = [f.lineno for f in frames if f.filename == str(candidate)]
    return sites[-1] if sites else None


def probe(candidate):
    """Replace just the test method in this disposable worker, leaving fixtures intact."""
    phase = "load"
    try:
        suite = load_candidate(candidate)
        tests = list(_leaves(suite))
        if len(tests) != 1 or not isinstance(tests[0], unittest.TestCase):
            return {"status": "unverified"}
        test = tests[0]
        cls = type(test)
        name = test._testMethodName
        original = getattr(cls, name)
        if not name.startswith("test") or getattr(original, "__unittest_skip__", False):
            return {"status": "unverified"}
        reached = []

        def placeholder(self):
            reached.append(True)

        async def coroutine(self):
            placeholder(self)

        # Keep custom runners, class/module fixtures and cleanup. This process exits
        # after one observation and the selected source on disk is never changed.
        setattr(cls, name, coroutine if inspect.iscoroutinefunction(original) else placeholder)
        phase = "fixture"

        class Report(unittest.TestResult):
            def addError(self, test, err):
                self.site = _location(err[2], candidate)
                super().addError(test, err)

            def addFailure(self, test, err):
                self.site = _location(err[2], candidate)
                super().addFailure(test, err)

        result = Report()
        suite.run(result)
        if result.errors or result.failures:
            return {"status": "fixture_failed", "line": getattr(result, "site", None)}
        if result.testsRun != 1 or result.skipped or result.expectedFailures or not result.wasSuccessful() or reached != [True]:
            return {"status": "unverified"}
        return {"status": "setup_ready"}
    except Exception as exc:
        return {"status": phase + "_failed", "line": _location(exc.__traceback__, Path(candidate))}
