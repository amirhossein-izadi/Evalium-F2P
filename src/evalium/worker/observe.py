"""Container entry point for one isolated test observation."""

from functools import partial
import json
from pathlib import Path
import sys
import traceback

if __package__:
    from ..failure_paths import exception_fields
    from ..native_runner.recipes import COMMAND_RUNNERS, panel_function_selectors
    from .candidate import load_candidate, run_suite
    from .coverage_metrics import COVERAGE_ERROR as _COVERAGE_ERROR
    from .coverage_metrics import TestBodyContext, patch_coverage, start_coverage
    from .panel import run_panel
    from .trace_access import collect
else:
    sys.path[:0] = ["/worker-lib", "/coverage-lib", "/repo"]
    from evalium_runtime.failure_paths import exception_fields
    from evalium_runtime.native_runner.recipes import COMMAND_RUNNERS, panel_function_selectors
    from evalium_runtime.worker.candidate import load_candidate, run_suite
    from evalium_runtime.worker.coverage_metrics import COVERAGE_ERROR as _COVERAGE_ERROR
    from evalium_runtime.worker.coverage_metrics import TestBodyContext, patch_coverage, start_coverage
    from evalium_runtime.worker.panel import run_panel
    from evalium_runtime.worker.trace_access import collect


# Coverage loads this module's registered plugin by name. The standalone
# worker performs one observation per process.
def coverage_init(reg, options):
    reg.add_dynamic_context(_body_context)


def observe(mode, panel, changed, repo=Path("/repo"), candidate="/candidate.py"):
    global _body_context
    body_context = _body_context = TestBodyContext()
    roots = [repo]
    alias = Path("/testbed")
    if alias.exists() and alias != repo and repo.samefile(alias):
        roots.append(alias)
    if mode == "setup_probe":
        if __package__:
            from .setup_probe import probe
        else:
            from evalium_runtime.worker.setup_probe import probe
        return probe(candidate)
    if mode == "trace_access":
        if (isinstance(panel, dict) and "command" in panel and panel_function_selectors(panel) is None
                and not COMMAND_RUNNERS.get(panel.get("family"), {}).get("trace_inline")):
            return {"status": "unsupported_runner", "routes": []}
        try:
            return collect(partial(run_panel, body_context=body_context), panel, changed, roots)
        except Exception:
            return {"status": "trace_error", "routes": []}
    cov = None
    coverage_error = _COVERAGE_ERROR
    if not coverage_error and changed:
        try:
            cov = start_coverage(roots, changed, __name__)
        except Exception as exc:
            coverage_error = type(exc).__name__ + ": " + str(exc)
    try:
        if mode == "developer_combined":
            result = run_panel(panel["selected"], body_context)
            result["panel"] = run_panel(panel["preexisting"], body_context)
        elif mode == "confirm_clock":
            # Extra base-only process. Never alter time in primary observations.
            from unittest.mock import patch
            second = panel["second"]
            with patch("time.time", lambda: float(second)):
                result = run_suite(load_candidate(candidate), candidate, body_context)
            result["replayed_second"] = second
        elif mode == "panel":
            result = run_panel(panel, body_context)
        else:
            result = run_suite(load_candidate(candidate), candidate, body_context, diagnose=mode == "prerequisites")
            if mode == "combined":
                result["panel"] = run_panel(panel, body_context)
    except Exception as exc:
        result = {"status": "load_error", **exception_fields(exc), "detail": traceback.format_exc()[-3500:]}
    finally:
        if cov is not None:
            cov.stop()
    if cov is None:
        result.update(coverage_measured=False, test_body_coverage_measured=False)
        if coverage_error:
            result["coverage_error"] = coverage_error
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
    from evalium_runtime.failure_paths import track_temp_directory

    if hasattr(sys, "addaudithook"):
        from evalium_runtime.worker.loopback import ports

        sys.addaudithook(track_temp_directory)
        sys.addaudithook(ports.observe)
    result = observe(sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]))
    # A test may write a partial line before raising. Keep the one-record protocol.
    print("\nEVALIUM_RESULT=" + json.dumps(result))
