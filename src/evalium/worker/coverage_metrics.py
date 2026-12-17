"""Measure changed statements and branches, scoped to the selected test body."""

import inspect
import os
from glob import escape

from .assertion_keys import AssertionOrigins


COVERAGE_ERROR = os.environ.get("EVALIUM_COVERAGE_UNAVAILABLE")
Coverage = None
CoveragePlugin = object
PythonFileReporter = None
if not COVERAGE_ERROR:
    try:
        from coverage import Coverage, CoveragePlugin
        from coverage.python import PythonFileReporter
    except Exception as exc:
        # Coverage is optional even when a wheel imports on newer interpreters.
        COVERAGE_ERROR = type(exc).__name__


class TestBodyContext(CoveragePlugin):
    """Trace the selected callable and its descendants, excluding collection and fixtures."""

    def __init__(self):
        self.code = None
        self.entered = False
        self.calls = 0
        self.complete = True
        self.origins = AssertionOrigins()

    def expect(self, method):
        # Decorated methods can share a wrapper's code object with setUp or
        # fixtures. Attribute the original test implementation when available.
        try:
            self.code = getattr(inspect.unwrap(method), "__code__", None)
        except ValueError:  # cyclic __wrapped__ chain
            self.code = None
        self.entered = False
        self.origins.start(self.code)

    def dynamic_context(self, frame):
        if frame.f_code is self.code:
            self.entered = True
            return "test_body"
        return None

    def finish(self):
        self.origins.stop()
        self.calls += 1
        self.complete = self.complete and self.entered
        self.code = None


def start_coverage(roots, changed, plugin):
    # Only these files contribute to the score. Native wheels can use the C
    # tracer and pure Python wheels fall back to their available tracer.
    cov = Coverage(data_file=None, config_file=False, branch=True,
                   include=[escape(str(root / name)) for root in roots for name in changed])
    cov.set_option("run:plugins", [plugin])
    cov.start()
    return cov


def patch_coverage(cov, changed, repo, roots, measure_body):
    """Changed source statements and possible outgoing arcs from changed decisions."""
    data = cov.get_data()
    metrics = {"changed_lines": {}, "changed_branches": {}}
    scopes = [("", None)]
    if measure_body:
        scopes.append(("test_body_", "test_body"))
        metrics.update(test_body_changed_lines={}, test_body_changed_branches={}, test_body_entries={})
    for name, changes in changed.items():
        reporter = PythonFileReporter(str(repo / name), cov)
        eligible = set(changes) & reporter.lines()
        branch_sources = {line for line, exits in reporter.exit_counts().items()
                          if exits > 1 and line in eligible} - reporter.no_branch_lines()
        arcs = {(src, dst) for src, dst in reporter.arcs()
                if src in branch_sources and dst not in reporter.excluded_lines()}
        for prefix, context in scopes:
            if context is None:
                data.set_query_contexts(None)
            else:
                data.set_query_context(context)
            executed = set()
            taken = set()
            entries = set()
            for root in roots:
                path = str(root / name)
                executed.update(reporter.translate_lines(data.lines(path) or ()))
                raw_arcs = data.arcs(path) or ()
                taken.update(reporter.translate_arcs(raw_arcs))
                if context:
                    # Negative arc sources identify first lines of entered code objects.
                    entries.update(-src for src, dst in raw_arcs if src < 0 and dst > 0)
            if context:
                metrics["test_body_entries"][name] = sorted(entries)
            metrics[prefix + "changed_lines"][name] = {
                "eligible": sorted(eligible), "hit": sorted(eligible & executed),
            }
            metrics[prefix + "changed_branches"][name] = {
                "eligible": [list(arc) for arc in sorted(arcs)],
                "hit": [list(arc) for arc in sorted(arcs & taken)],
            }
    return metrics
