import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evalium.developer_selectors import developer_panel, production_frames, selector_observations
from evalium.review import test_excerpt as excerpt
from evalium.native_runner.callbacks import _runner_class, run_function_panel
from evalium.native_runner.recipes import FUNCTION_RUNNERS, panel_function_selectors
from evalium.native_runner.selectors import resolve_function_selectors
from evalium.worker.panel import run_panel


def test_collection_failure_is_diagnostic_not_a_test_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    (tmp_path / "test_uncollectable.py").write_text(
        "raise OSError(30, 'private detail', '/private/path')\n\ndef test_missing(): pass\n"
    )
    selector = "test_uncollectable.py::test_missing"
    result = run_panel([selector], Mock())
    assert result["collection_errors"] == [
        {"nodeid": "test_uncollectable.py", "exception": "OSError", "errno": 30}
    ]
    assert result["calls"] == result["call_failures"] == {}
    assert selector_observations([result], selector)[0]["status"] == "runner_error"
    assert "private" not in str(result)


def resolve_legacy_functions(root, selectors, changed_files=None):
    recipe = FUNCTION_RUNNERS["sympy"]
    return resolve_function_selectors(root, selectors, changed_files,
                                      search_root=recipe["search_root"], test_glob=recipe["test_glob"])


class FrozenFunctionSelectors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.file = self.root / "sympy" / "tests" / "test_examples.py"
        self.file.parent.mkdir(parents=True)
        self.file.write_text("def test_outcome():\n    assert 0 == 1\n\ndef test_outcome_extra():\n    pass\n")
        self.native = {"family": "sympy", "command": ["bin/test", "-C", "--verbose"]}

    def test_resolves_swebench_aliases_without_substring_matches(self):
        name = "sympy/tests/test_examples.py"
        for alias in ("test_outcome", name + ":test_outcome", name + "::test_outcome"):
            with self.subTest(alias=alias):
                self.assertEqual(resolve_legacy_functions(self.root, [alias]), {alias: name + "::test_outcome"})
                self.assertEqual(excerpt(self.root, alias), "def test_outcome():\n    assert 0 == 1")
        with self.assertRaises(ValueError):
            resolve_legacy_functions(self.root, ["test_outcome", name + ":test_outcome"])
        for invalid in ("../sympy/test_x.py:test_outcome", "--help", "sympy/tests/test_examples.py"):
            self.assertIsNone(developer_panel(self.native, [invalid]))

    def test_ambiguous_missing_or_symlinked_nodes_have_no_verdict(self):
        (self.file.parent / "test_same.py").write_text("def test_outcome(): pass\n")
        for name in ("test_outcome", "test_missing"):
            with self.assertRaises(ValueError):
                resolve_legacy_functions(self.root, [name])
            self.assertIsNone(excerpt(self.root, name))
        with tempfile.TemporaryDirectory() as outside:
            dest = Path(outside) / "test_secret.py"
            dest.write_text("def test_secret(): pass\n")
            link = self.file.parent / dest.name
            link.symlink_to(dest)
            with self.assertRaises(ValueError):
                resolve_legacy_functions(self.root, ["sympy/tests/test_secret.py:test_secret"])

    def test_frozen_gold_file_refines_ambiguous_display_without_relabelling(self):
        source = self.file.relative_to(self.root).as_posix()
        other = self.file.parent / "test_duplicate.py"
        other.write_text("def test_outcome(): pass\n")
        alias = "test_outcome"
        panel = developer_panel(self.native, [alias], changed_files=[source, "sympy/core/impl.py"])
        resolved = resolve_legacy_functions(self.root, panel["function_selectors"], panel["changed_test_files"])
        self.assertEqual(resolved, {alias: source + "::" + alias})
        self.assertIn("assert 0 == 1", excerpt(self.root, alias, changed_files=[source]))
        for invalid in ([], ["../sympy/tests/test_examples.py"], [source, other.relative_to(self.root).as_posix()]):
            with self.assertRaises(ValueError):
                resolve_legacy_functions(self.root, [alias], invalid)
        # A qualified selector in an unrelated file cannot widen a bare selector's scope.
        with self.assertRaises(ValueError):
            resolve_legacy_functions(self.root, [alias, source + ":test_outcome_extra"], [])

    def test_native_events_keep_failure_identity_and_reject_incomplete_runs(self):
        namespace = {}
        exec(compile(self.file.read_text(), str(self.file), "exec"), namespace)
        selected = namespace["test_outcome"]
        entered = []
        class Runner:
            def __init__(self, reporter, kw):
                self.reporter = reporter

            def test_file(self, _):
                for name, fn in namespace.items():
                    if name.startswith("test_") and self.matches(fn):
                        entered.append(fn.__name__)
                        self.reporter.entering_test(fn)
                        try:
                            fn()
                        except Exception as exc:
                            self.reporter.test_fail((type(exc), exc, exc.__traceback__))

        context = Mock()
        panel = developer_panel(self.native, ["test_outcome"])
        attributed = []
        def frame_filter(frames):
            attributed.extend(frames)
            return production_frames(attributed)
        with patch("evalium.native_runner.callbacks.importlib.import_module", return_value=Mock(SymPyTests=Runner)), patch.dict(os.environ):
            obs = run_function_panel(panel, context, frame_filter, self.root)
        # The assertion in this test has no production callees. A repository-
        # local dispatcher must never be treated as causal evidence of a kill.
        self.assertEqual(attributed, [])
        self.assertEqual(obs["call_failures"]["test_outcome"]["production_frames"], [])
        self.assertEqual(entered, ["test_outcome"])
        context.expect.assert_called_once_with(selected)
        context.finish.assert_called_once_with()
        item, = selector_observations([obs], "test_outcome")
        self.assertEqual(item["status"], "assertion_failure")
        self.assertTrue(item["in_test_body"])
        self.assertEqual(item["test_line"], 2)
        self.assertIn("AssertionError", item["detail"])
        with patch("evalium.native_runner.callbacks.importlib.import_module",
                   return_value=Mock(SymPyTests=Mock())), patch.dict(os.environ):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                run_function_panel(panel, context, production_frames, self.root)


class CallbackRunnerTests(unittest.TestCase):
    def test_non_sympy_package_uses_same_selector_and_callback_execution(self):
        recipe = {
            "module_candidates": ("toolkit.testing",),
            "runner_class": "FileTests",
            "search_root": "product",
            "test_glob": "*_test.py",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            product = root / "product"
            product.mkdir()
            path = product / "parser_test.py"
            path.write_text("def test_parse(): pass\n")
            namespace = {}
            exec(compile(path.read_text(), str(path), "exec"), namespace)

            class FileTests:
                def __init__(self, reporter, kw):
                    self.reporter = reporter

                def test_file(self, file):
                    if Path(file) != path:
                        raise ValueError("Unexpected source file")
                    function = namespace["test_parse"]
                    if self.matches(function):
                        self.reporter.entering_test(function)
                        function()
                        self.reporter.test_pass()

            with patch.dict(FUNCTION_RUNNERS, {"callback-demo": recipe}):
                native = {"family": "callback-demo", "command": ["run-tests"]}
                self.assertIsNone(panel_function_selectors(native))
                panel = developer_panel(native, ["test_parse"],
                                        changed_files=["product/parser_test.py"])
                ctx = Mock()
                with patch("evalium.native_runner.callbacks.importlib.import_module",
                           return_value=Mock(FileTests=FileTests)) as load:
                    result = run_function_panel(panel, ctx, production_frames, root)
                load.assert_called_once_with("toolkit.testing")
            self.assertEqual(result["calls"], {"test_parse": "passed"})
            self.assertEqual(result["resolved_selectors"], {"test_parse": "product/parser_test.py::test_parse"})
            self.assertEqual(excerpt(root, "test_parse", changed_files=["product/parser_test.py"]),
                             "def test_parse(): pass")
            ctx.expect.assert_called_once_with(namespace["test_parse"])
            ctx.finish.assert_called_once_with()

    def test_archived_panels_still_dispatch_to_the_function_runner(self):
        legacy = {"family": "sympy", "sympy_selectors": ["test_parse"], "command": ["bin/test"]}
        self.assertEqual(panel_function_selectors(legacy), ["test_parse"])
        context = Mock()
        with patch("evalium.native_runner.callbacks.run_function_panel") as run:
            self.assertIs(run_panel(legacy, context), run.return_value)
        run.assert_called_once_with(legacy, context, production_frames)

    def test_import_fallback_does_not_hide_a_missing_dependency(self):
        recipe = FUNCTION_RUNNERS["sympy"]
        runner_class = Mock()
        missing_runner = ModuleNotFoundError(name=recipe["module_candidates"][0])
        with patch("evalium.native_runner.callbacks.importlib.import_module",
                   side_effect=[missing_runner, Mock(SymPyTests=runner_class)]) as load:
            self.assertIs(_runner_class(recipe), runner_class)
            self.assertEqual([c.args[0] for c in load.call_args_list], list(recipe["module_candidates"]))
        missing_dependency = ModuleNotFoundError(name="dependency_missing_inside_runner")
        with patch("evalium.native_runner.callbacks.importlib.import_module", side_effect=missing_dependency) as load:
            with self.assertRaises(ModuleNotFoundError) as err:
                _runner_class(recipe)
        self.assertIs(err.exception, missing_dependency)
        load.assert_called_once()
