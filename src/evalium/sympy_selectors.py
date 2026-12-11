"""Execute exact frozen selectors with the historical SymPy test runner."""
import ast
import importlib
import inspect
import os
from pathlib import Path
import re
import traceback


_TEST_FILE = re.compile(r"sympy/(?:\w+/)*test_\w+\.py", re.ASCII)
_SELECTOR = re.compile(r"(?:(" + _TEST_FILE.pattern + r")(?:::|:))?(test_\w+)", re.ASCII)


def sympy_selector(selector):
    return _SELECTOR.fullmatch(selector)


def resolve_sympy_selectors(root, selectors, changed_files=None):
    """SWE-bench logs use bare names for passes, and sometimes file:name for failures."""
    root = Path(root).resolve()
    requests = {key: sympy_selector(key) for key in selectors}
    if not requests or not all(requests.values()):
        raise ValueError("Unsupported SymPy selector")
    matches = {key: [] for key in requests}
    paths = {(root / spec[1]) for spec in requests.values() if spec[1]}
    bare_paths = set()
    if any(spec[1] is None for spec in requests.values()):
        if changed_files is None:
            bare_paths.update((root / "sympy").rglob("test_*.py"))
        else:
            # Some SWE-bench versions report a bare function name shared by
            # unrelated files. Use only frozen patch paths for that name.
            bare_paths.update(root / file for file in changed_files
                              if _TEST_FILE.fullmatch(file))
        paths.update(bare_paths)
    for path in sorted(paths):
        if not path.resolve().is_relative_to(root) or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        relevant = {key: spec[2] for key, spec in requests.items() if spec[1] == rel or (spec[1] is None and path in bare_paths)}
        source = path.read_text(encoding="utf-8")
        relevant = {key: name for key, name in relevant.items() if name in source}
        if relevant:
            names = [node.name for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
            for key, name in relevant.items():
                matches[key].extend([rel + "::" + name] * names.count(name))
    if any(len(hits) != 1 for hits in matches.values()):
        raise ValueError("Missing or ambiguous SymPy selector")
    nodes = {key: hits[0] for key, hits in matches.items()}
    if len(set(nodes.values())) != len(nodes):
        raise ValueError("Multiple selectors identify the same SymPy function")
    return nodes


class SympyResults:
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
            raise ValueError("Native runner imported a different SymPy tree")

    def entering_filename(self, filename, n):
        pass

    def leaving_filename(self):
        if self.active is not None:
            raise ValueError("SymPy test outcome missing")

    def entering_test(self, f):
        code = inspect.unwrap(f).__code__
        path = Path(code.co_filename).resolve().relative_to(self.root)
        node = path.as_posix() + "::" + code.co_name
        if self.active is not None or node not in self.by_node or self.by_node[node] in self.calls:
            raise ValueError("Unexpected or duplicate SymPy test")
        self.active = self.by_node[node]
        self.context.expect(f)

    def record(self, status):
        if self.active is None:
            raise ValueError("SymPy runner emitted an outcome outside a test")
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
            raise ValueError("SymPy collection failed") from exc_info[1]
        frames = traceback.extract_tb(exc_info[2])
        path, name = self.nodes[self.active].split("::")
        body = [i for i, f in enumerate(frames) if Path(f.filename).resolve() == self.root / path and f.name == name]
        # Older SymPy places its own dispatcher under sympy/utilities/. Only
        # frames called by the selected test can attribute an error to product code.
        descendants = frames[body[-1] + 1:] if body else []
        detail = "".join(traceback.format_exception(*exc_info))[-3500:]
        from .failure_paths import failure_fingerprint

        message = str(exc_info[1])
        self.failures[self.active] = {
            "in_test_body": bool(body), "test_line": frames[body[-1]].lineno if body else None,
            "production_frames": self.production_frames((f.filename, f.lineno, f.name) for f in descendants),
            "exception": exc_info[0].__name__, "exception_bases": [cls.__name__ for cls in exc_info[0].__mro__],
            "failure_fingerprint": failure_fingerprint(message),
            "detail": detail, "message": message[-1200:],
        }
        if not body:
            self.errors.append(self.active)
        self.record("failed" if body else "error")

    test_exception = test_fail

    def import_error(self, filename, exc_info):
        raise ValueError("Cannot import native test file " + str(filename)) from exc_info[1]


def run_sympy_panel(panel, context, production_frames, root="/repo"):
    root = Path(root).resolve()
    nodes = resolve_sympy_selectors(root, panel["sympy_selectors"], panel.get("changed_test_files"))
    command = panel["command"]
    if "-C" in command or "--no-cache" in command:
        os.environ["SYMPY_USE_CACHE"] = "no"
    os.environ.update(panel.get("env", {}))
    try:
        native = importlib.import_module("sympy.testing.runtests")
    except ModuleNotFoundError as exc:
        if exc.name not in {"sympy.testing", "sympy.testing.runtests"}:
            raise
        native = importlib.import_module("sympy.utilities.runtests")
    reporter = SympyResults(root, nodes, context, production_frames)
    grouped = {}
    for node in nodes.values():
        file, function = node.split("::")
        grouped.setdefault(file, set()).add(function)
    for file, names in grouped.items():
        runner = native.SymPyTests(reporter, kw=tuple(sorted(names)))
        # The native -k uses substring matching. Enforce frozen function identity.
        runner.matches = lambda f: f.__name__ in names
        runner.test_file(str(root / file))
    if reporter.active is not None or reporter.calls.keys() != nodes.keys():
        raise ValueError("Incomplete SymPy native test run")
    passed = all(status == "passed" for status in reporter.calls.values())
    return {"status": "passed" if passed else "panel_failure", "exit_code": int(not passed),
            "calls": reporter.calls, "call_failures": reporter.failures,
            "failure_details": {key: failure["detail"] for key, failure in reporter.failures.items()},
            "setup_or_teardown_errors": reporter.errors, "resolved_selectors": nodes}
