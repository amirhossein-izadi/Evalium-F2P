"""Run native pre-existing test panels and report exact selector outcomes."""

import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from unittest.mock import patch

from ..developer_selectors import unittest_command_result
from ..failure_paths import causal_product_exception, exception_fields, production_frames
from ..native_runner.recipes import COMMAND_RUNNERS, panel_function_selectors
from .assertion_evidence import assertion_evidence
from .trace_access import run_native


def run_panel(selectors, body_context, *, inline=False):
    if isinstance(selectors, dict) and panel_function_selectors(selectors) is not None:
        from ..native_runner.callbacks import run_function_panel

        return run_function_panel(selectors, body_context, production_frames)
    if isinstance(selectors, dict) and "command" in selectors:
        return run_native_panel(selectors, inline=inline, body_context=body_context)
    if isinstance(selectors, dict):
        with patch.dict(os.environ, selectors.get("env", {})):
            return run_pytest_panel(selectors["pytest"], selectors["options"], body_context)
    return run_pytest_panel(selectors, [], body_context)


def run_native_panel(selectors, *, inline, body_context):
    env = dict(os.environ, **selectors.get("env", {}))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    recipe = COMMAND_RUNNERS.get(selectors.get("family"))
    if recipe is None:
        raise ValueError("Unsupported command runner family: " + str(selectors.get("family")))
    for name, value in recipe.get("env_defaults", {}).items():
        env.setdefault(name, value)
    if "unittest_selectors" in selectors:
        from ..native_runner.unittest_results import run_unittest_panel

        return run_unittest_panel(selectors, body_context, lambda: run_native(selectors["command"], env))
    exact = "django_selectors" in selectors
    if inline:
        command = selectors["command"]
        flag = recipe.get("inline_flag")
        if flag and flag not in command:
            command = [*command[:2], flag, *command[2:]]
        proc = run_native(command, env, split_streams=exact)
    else:
        proc = subprocess.run(selectors["command"], stdout=subprocess.PIPE, env=env,
                              stderr=subprocess.PIPE if exact else subprocess.STDOUT, universal_newlines=True)
    if exact:
        return unittest_command_result(proc, selectors["django_selectors"])
    patterns = {"django": r"Ran [1-9]\d* tests?", "sympy": r"(?:tests finished:\s*[1-9]\d* passed\b|\b[1-9]\d* tests? passed\b)",
                "tox": r"[1-9]\d* passed"}
    passed = proc.returncode == 0 and re.search(patterns[selectors["family"]], proc.stdout)
    return {"status": "passed" if passed else "panel_failure", "detail": proc.stdout[-4000:],
            "exit_code": proc.returncode, "coverage_measured": False}


def run_pytest_panel(selectors, options, body_context):
    import pytest

    class PanelResults:
        def __init__(self):
            self.calls = {}
            self.errors = []
            self.failure_details = {}
            self.failures = {}
            self.collection_errors = []

        def pytest_collectreport(self, report):
            if not report.failed:
                return
            # Keep collection diagnostics separate from test outcomes. The full
            # traceback may include test source or captured output.
            errors = re.findall(r"^E\s+(\w+Error):(?: \[Errno (\d+)\])?", str(report.longrepr), re.M)
            name, number = errors[-1] if errors else (None, None)
            self.collection_errors.append({"nodeid": report.nodeid, "exception": name,
                                           "errno": int(number) if number else None})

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
                    **exception_fields(info.value),
                    **(assertion_evidence(info.value, tb, getattr(call, "start", None)) if body else {}),
                    "causal_product_exception": causal_product_exception(info.value),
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
            **({"collection_errors": outcomes.collection_errors} if outcomes.collection_errors else {}),
            "setup_or_teardown_errors": outcomes.errors, "failure_details": outcomes.failure_details,
            "call_failures": outcomes.failures,
            "exit_code": int(code)}
