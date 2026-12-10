"""Container entry point. Compatible with the historical CPython 3.9 snapshot."""
from collections import Counter
from hashlib import sha256
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import subprocess
import re
import traceback
import unittest

sys.path[:0] = ["/worker-lib", "/coverage-lib", "/repo"]
if __package__:
    from ..developer_selectors import production_frames
else:
    from developer_selectors import production_frames
_COVERAGE_ERROR = os.environ.get("EVALIUM_COVERAGE_UNAVAILABLE")
Coverage = None
CoveragePlugin = object
PythonFileReporter = None
if not _COVERAGE_ERROR:
    try:
        from coverage import Coverage, CoveragePlugin
        from coverage.python import PythonFileReporter
    except (ImportError, OSError) as exc:
        _COVERAGE_ERROR = type(exc).__name__


class TestBodyContext(CoveragePlugin):
    """Trace the selected callable and its descendants, excluding collection and fixtures."""

    def __init__(self):
        self.code = None
        self.entered = False
        self.calls = 0
        self.complete = True

    def expect(self, method):
        # Decorated methods can share a wrapper's code object with setUp or
        # fixtures. Attribute the original test implementation when available.
        try:
            self.code = getattr(inspect.unwrap(method), "__code__", None)
        except ValueError:  # cyclic __wrapped__ chain
            self.code = None
        self.entered = False

    def dynamic_context(self, frame):
        if frame.f_code is self.code:
            self.entered = True
            return "test_body"
        return None

    def finish(self):
        self.calls += 1
        self.complete = self.complete and self.entered
        self.code = None


# The standalone worker runs exactly one observation per process. Coverage
# loads this module's registered plugin by name when it starts the tracer.
def coverage_init(reg, options):
    reg.add_dynamic_context(body_context)


def load_candidate(path="/candidate.py"):
    spec = importlib.util.spec_from_file_location("test_candidate", path)
    module = importlib.util.module_from_spec(spec)
    # Candidates that set ROOT_URLCONF=__name__ resolve it through sys.modules.
    sys.modules.setdefault("test_candidate", module)
    source = Path(path).read_text(errors="ignore")
    if "django" in source:
        # Django TestCase subclasses cannot run under a bare unittest loader:
        # settings must exist before override_settings/decorators apply. Use a
        # throwaway in-memory configuration; candidates needing the project's
        # own test settings still fail as errors, as they would without it.
        try:
            from django.conf import settings as django_settings
            if not django_settings.configured:
                django_settings.configure(
                    DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}},
                    INSTALLED_APPS=["django.contrib.contenttypes"],
                    LANGUAGE_CODE="en-us", USE_I18N=True, SECRET_KEY="evalium-screening")
                import django
                django.setup()
        except Exception:
            pass
    spec.loader.exec_module(module)
    return unittest.defaultTestLoader.loadTestsFromModule(module)


class Result(unittest.TestResult):
    def __init__(self, candidate):
        super().__init__()
        self.candidate = str(Path(candidate).resolve())
        self.subtest_counts = Counter()
        self.subtest_failures = []

    def startTest(self, test):
        super().startTest(test)
        self.test_id = test.id()
        body_context.expect(getattr(test, getattr(test, "_testMethodName", ""), None))

    def stopTest(self, test):
        body_context.finish()
        super().stopTest(test)

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.failure = self.failure_record(test, err, "assertion_failure")

    def addError(self, test, err):
        super().addError(test, err)
        self.failure = self.failure_record(test, err, "error")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        identity = subtest.id()
        self.subtest_counts[identity] += 1
        if err is not None:
            status = "assertion_failure" if err[0] is AssertionError else "error"
            record = self.failure_record(test, err, status)
            record.update(subtest=identity, occurrence=self.subtest_counts[identity], message=str(err[1]))
            self.subtest_failures.append(record)

    def failure_record(self, test, err, status):
        frames = traceback.extract_tb(err[2])
        method = getattr(test, "_testMethodName", None)
        test_lines = [f.lineno for f in frames if f.filename == self.candidate and f.name == method]
        in_body = bool(test_lines)
        production = production_frames((frame.filename, frame.lineno, frame.name) for frame in frames)
        return dict(status=status, test=test.id(), in_test_body=in_body, production_frames=production[-4:],
                            test_line=test_lines[-1] if test_lines else None,
                            exception_bases=[cls.__name__ for cls in err[0].__mro__],
                            exception=err[0].__name__, detail=self._exc_info_to_string(err, test)[-3500:])


def run_suite(suite, candidate="/candidate.py"):
    if suite.countTestCases() != 1:
        return {"status": "invalid_test_count"}
    result = Result(candidate)
    suite.run(result)
    unknown = {"status": "nonstandard_outcome"}
    if result.skipped or result.expectedFailures or result.unexpectedSuccesses or result.testsRun != 1:
        return unknown
    if result.subtest_failures:
        cases = result.subtest_failures
        if (result.errors or len(result.failures) != len(cases) or hasattr(result, "failure")
                or any(c["status"] != "assertion_failure" or not c["in_test_body"] for c in cases)):
            return unknown
        keys = sorted((c["subtest"], c["occurrence"], c["test_line"], c["message"]) for c in cases)
        digest = sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
        # Store one readable representative trace and the exact identity of all
        # failures. Replay matching compares the digest across base/variant runs.
        failure = cases[0].copy()
        lines = {case["test_line"] for case in cases}
        failure.update(test_line=next(iter(lines)) if len(lines) == 1 else None,
                       subtest_failure_digest=digest, subtest_failure_count=len(keys),
                       subtest_failures=[{"id": key[0], "occurrence": key[1], "line": key[2],
                                          "message": key[3][-500:]} for key in keys[:8]])
        return failure
    if result.errors or result.failures:
        if hasattr(result, "failure") and len(result.errors) + len(result.failures) == 1:
            return result.failure
        return unknown
    return {"status": "passed", "test": result.test_id}


def run_panel(selectors, *, inline=False):
    options = []
    if isinstance(selectors, dict) and "sympy_selectors" in selectors:
        from developer_selectors import production_frames
        from sympy_selectors import run_sympy_panel
        return run_sympy_panel(selectors, body_context, production_frames)
    if isinstance(selectors, dict) and "command" in selectors:
        env = dict(os.environ, **selectors.get("env", {}))
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        if selectors.get("family") == "tox":
            # The sandbox mounts the repository read-only; tox must keep its
            # work directory on the writable tmpfs instead of /repo/.tox.
            env.setdefault("TOX_WORK_DIR", "/tmp/toxwork")
        if inline:
            from trace_access import run_native
            command = selectors["command"]
            if selectors["family"] == "sympy" and "--no-subprocess" not in command:
                command = [*command[:2], "--no-subprocess", *command[2:]]
            proc = run_native(command, env)
        else:
            proc = subprocess.run(selectors["command"], stdout=subprocess.PIPE, env=env,
                                  stderr=subprocess.STDOUT, universal_newlines=True)
        if "django_selectors" in selectors:
            from developer_selectors import django_result
            return django_result(proc.stdout, proc.returncode, selectors["django_selectors"])
        patterns = {"django": r"Ran [1-9]\d* tests?", "sympy": r"(?:tests finished:\s*[1-9]\d* passed\b|\b[1-9]\d* tests? passed\b)",
                    "tox": r"[1-9]\d* passed"}
        passed = proc.returncode == 0 and re.search(patterns[selectors["family"]], proc.stdout)
        return {"status": "passed" if passed else "panel_failure", "detail": proc.stdout[-4000:],
                "exit_code": proc.returncode, "coverage_measured": False}
    if isinstance(selectors, dict):
        options = selectors["options"]
        selectors = selectors["pytest"]

    import pytest

    class PanelResults:
        def __init__(self):
            self.calls = {}
            self.errors = []
            self.failure_details = {}
            self.failures = {}

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item):
            body_context.expect(getattr(item, "obj", None))
            try:
                yield
            finally:
                body_context.finish()

        def pytest_runtest_makereport(self, item, call):
            if call.when == "call" and call.excinfo is not None:
                info = call.excinfo
                name = getattr(item, "originalname", None) or item.name.split("[")[0]
                body = any(str(frame.path) == str(item.fspath) and frame.name == name for frame in info.traceback)
                tb = info.value.__traceback__
                frames = traceback.extract_tb(tb)
                detail = "".join(traceback.format_exception(info.type, info.value, tb))[-3500:]
                self.failures[item.nodeid] = {
                    "production_frames": production_frames((f.filename, f.lineno, f.name) for f in frames),
                    "exception": info.type.__name__, "exception_bases": [cls.__name__ for cls in info.type.__mro__],
                    "in_test_body": body, "detail": detail, "message": str(info.value)[-1200:],
                }

        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.calls[report.nodeid] = report.outcome
                if report.failed:
                    self.failure_details[report.nodeid] = report.longreprtext[-2200:]
            elif report.outcome != "passed":
                self.errors.append(report.nodeid)

    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    outcomes = PanelResults()
    code = pytest.main(["-p", "no:cacheprovider", *options, *selectors], plugins=[outcomes])
    passed = code == 0 and all(
        any(node == target or node.startswith(target + "[") for node in outcomes.calls) for target in selectors
    ) and not outcomes.errors
    passed = passed and all(status == "passed" for status in outcomes.calls.values())
    return {"status": "passed" if passed else "panel_failure", "calls": outcomes.calls,
            "setup_or_teardown_errors": outcomes.errors, "failure_details": outcomes.failure_details,
            "call_failures": outcomes.failures,
            "exit_code": int(code)}


def patch_coverage(cov, changed, repo, roots, measure_body):
    """Changed source statements and possible outgoing arcs from changed decisions."""
    data = cov.get_data()
    metrics = {"changed_lines": {}, "changed_branches": {}}
    scopes = [("", None)]
    if measure_body:
        scopes.append(("test_body_", "test_body"))
        metrics.update(test_body_changed_lines={}, test_body_changed_branches={})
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
            for root in roots:
                path = str(root / name)
                executed.update(reporter.translate_lines(data.lines(path) or ()))
                taken.update(reporter.translate_arcs(data.arcs(path) or ()))
            metrics[prefix + "changed_lines"][name] = {
                "eligible": sorted(eligible), "hit": sorted(eligible & executed),
            }
            metrics[prefix + "changed_branches"][name] = {
                "eligible": [list(arc) for arc in sorted(arcs)],
                "hit": [list(arc) for arc in sorted(arcs & taken)],
            }
    return metrics


def observe(mode, panel, changed, repo=Path("/repo"), candidate="/candidate.py"):
    global body_context
    body_context = TestBodyContext()
    roots = [repo]
    alias = Path("/testbed")
    if alias.exists() and alias != repo and repo.samefile(alias):
        roots.append(alias)
    if mode == "trace_access":
        from trace_access import collect
        if isinstance(panel, dict) and "command" in panel and panel.get("family") not in {"django", "sympy"}:
            return {"status": "unsupported_runner", "routes": []}
        try:
            return collect(run_panel, panel, changed, roots)
        except Exception:
            return {"status": "trace_error", "routes": []}
    cov = None
    if not _COVERAGE_ERROR:
        cov = Coverage(data_file=None, config_file=False, timid=True, branch=True,
                       include=[str(root / "*") for root in roots])
        cov.set_option("run:plugins", [__name__])
        cov.start()
    try:
        if mode == "developer_combined":
            result = run_panel(panel["selected"])
            result["panel"] = run_panel(panel["preexisting"])
        elif mode == "panel":
            result = run_panel(panel)
        else:
            result = run_suite(load_candidate(candidate), candidate)
            if mode == "combined":
                result["panel"] = run_panel(panel)
    except Exception as exc:
        result = {"status": "load_error", "exception": type(exc).__name__,
                  "detail": traceback.format_exc()[-3500:]}
    finally:
        if cov is not None:
            cov.stop()
    if cov is None:
        result.update(coverage_measured=False, test_body_coverage_measured=False, coverage_error=_COVERAGE_ERROR)
        return result
    if not result.get("coverage_measured", True) or not result.get("panel", {}).get("coverage_measured", True):
        result.update(coverage_measured=False, test_body_coverage_measured=False)
        return result
    measure_body = body_context.calls > 0 and body_context.complete
    try:
        metrics = patch_coverage(cov, changed, repo, roots, measure_body)
    except Exception as exc:
        # A file incompatible with the image's Python can be outside the
        # executed path. Its measurement failure must not change the F2P result.
        result.update(coverage_measured=False, test_body_coverage_measured=False,
                      coverage_error=type(exc).__name__ + ": " + str(exc))
    else:
        result.update(metrics, coverage_measured=True, test_body_coverage_measured=measure_body)
    return result


if __name__ == "__main__":
    result = observe(sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]))
    print("EVALIUM_RESULT=" + json.dumps(result))
