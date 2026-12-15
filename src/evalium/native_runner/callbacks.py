"""Execute file-based native test runners that expose function callbacks."""

import importlib
import inspect
import os
from pathlib import Path
from time import time
import traceback
from unittest.mock import patch

from ..failure_paths import causal_product_exception, exception_fields
from ..worker.assertion_evidence import assertion_evidence
from .recipes import FUNCTION_RUNNERS, panel_function_selectors
from .selectors import resolve_function_selectors


class FunctionResults:
    """Collect the native runner callbacks, with exact callable and file identity."""

    def __init__(self, root, nodes, context, production_frames):
        self.root = root
        self.nodes = nodes
        self.by_node = {node: key for key, node in nodes.items()}
        self.context = context
        self.production_frames = production_frames
        self.calls = {}
        self.failures = {}
        self.active = None
        self.errors = []
        self.slow_test_functions = []
        self.fast_test_functions = []

    def root_dir(self, dirname):
        if Path(dirname).resolve() != self.root:
            raise ValueError("Native runner imported a different repository tree")

    def entering_filename(self, filename, n):
        pass

    def leaving_filename(self):
        if self.active is not None:
            raise ValueError("Native test outcome missing")

    def entering_test(self, f):
        code = inspect.unwrap(f).__code__
        path = Path(code.co_filename).resolve().relative_to(self.root)
        node = path.as_posix() + "::" + code.co_name
        if self.active is not None or node not in self.by_node or self.by_node[node] in self.calls:
            raise ValueError("Unexpected or duplicate native test")
        self.active = self.by_node[node]
        self.started = time()
        self.context.expect(f)

    def record(self, status):
        if self.active is None:
            raise ValueError("Native runner emitted an outcome outside a test")
        self.context.finish()
        self.calls[self.active] = status
        self.active = None

    def test_pass(self, *args):
        self.record("passed")

    def test_skip(self, *args, **kwargs):
        self.record("skipped")

    test_xfail = test_skip
    test_xpass = test_skip

    def test_fail(self, exc_info):
        if self.active is None:
            raise ValueError("Native collection failed") from exc_info[1]
        frames = traceback.extract_tb(exc_info[2])
        path, name = self.nodes[self.active].split("::")
        body = [i for i, f in enumerate(frames) if Path(f.filename).resolve() == self.root / path and f.name == name]
        # A repository-local dispatcher is runner machinery. Only frames
        # below the exact selected function can attribute an error to the product.
        descendants = frames[body[-1] + 1:] if body else []
        detail = "".join(traceback.format_exception(*exc_info))[-3500:]
        message = str(exc_info[1])
        self.failures[self.active] = {
            "in_test_body": bool(body), "test_line": frames[body[-1]].lineno if body else None,
            "production_frames": self.production_frames((f.filename, f.lineno, f.name) for f in descendants),
            **exception_fields(exc_info[1]),
            **(assertion_evidence(exc_info[1], exc_info[2], self.started) if body else {}),
            "causal_product_exception": causal_product_exception(exc_info[1]),
            "detail": detail, "message": message[-1200:],
        }
        if not body:
            self.errors.append(self.active)
        self.record("failed" if body else "error")

    test_exception = test_fail

    def import_error(self, filename, exc_info):
        raise ValueError("Cannot import native test file " + str(filename)) from exc_info[1]


def _runner_class(recipe):
    modules = recipe["module_candidates"]
    for module in modules:
        try:
            native = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            # A missing optional import inside the runner is a setup failure.
            # Only absence of the runner path itself permits trying an older path.
            missing = exc.name
            if not missing or not (module == missing or module.startswith(missing + ".")) or module == modules[-1]:
                raise
        else:
            return getattr(native, recipe["runner_class"])


def run_function_panel(panel, context, production_frames, root="/repo"):
    """Execute exact functions using the registered file-runner callback protocol."""
    root = Path(root).resolve()
    recipe = FUNCTION_RUNNERS[panel["family"]]
    nodes = resolve_function_selectors(
        root, panel_function_selectors(panel), panel.get("changed_test_files"),
        search_root=recipe["search_root"], test_glob=recipe["test_glob"],
    )
    extra_env = {}
    for flag, settings in recipe.get("flag_env", {}).items():
        if flag in panel.get("command", ()):
            extra_env.update(settings)
    extra_env.update(panel.get("env", {}))
    reporter = FunctionResults(root, nodes, context, production_frames)
    grouped = {}
    for node in nodes.values():
        file, function = node.split("::")
        grouped.setdefault(file, set()).add(function)
    with patch.dict(os.environ, extra_env):
        runner_class = _runner_class(recipe)
        for file, names in grouped.items():
            runner = runner_class(reporter, kw=tuple(sorted(names)))
            # Native keyword filters can select a sibling with a similar name.
            runner.matches = lambda function, selected=names: function.__name__ in selected
            runner.test_file(str(root / file))
    if reporter.active is not None or reporter.calls.keys() != nodes.keys():
        raise ValueError("Incomplete native function test run")
    passed = all(status == "passed" for status in reporter.calls.values())
    return {"status": "passed" if passed else "panel_failure", "exit_code": int(not passed),
            "calls": reporter.calls, "call_failures": reporter.failures,
            "failure_details": {key: failure["detail"] for key, failure in reporter.failures.items()},
            "setup_or_teardown_errors": reporter.errors, "resolved_selectors": nodes}
