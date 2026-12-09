import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evalium.developer_selectors import developer_panel, production_frames, selector_observations
from evalium.review import test_excerpt as excerpt
from evalium.sympy_selectors import resolve_sympy_selectors, run_sympy_panel


class FrozenSympySelectors(unittest.TestCase):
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
                self.assertEqual(resolve_sympy_selectors(self.root, [alias]), {alias: name + "::test_outcome"})
                self.assertEqual(excerpt(self.root, alias), "def test_outcome():\n    assert 0 == 1")
        with self.assertRaises(ValueError):
            resolve_sympy_selectors(self.root, ["test_outcome", name + ":test_outcome"])
        for invalid in ("../sympy/test_x.py:test_outcome", "--help", "sympy/tests/test_examples.py"):
            self.assertIsNone(developer_panel(self.native, [invalid]))

    def test_ambiguous_missing_or_symlinked_nodes_have_no_verdict(self):
        (self.file.parent / "test_same.py").write_text("def test_outcome(): pass\n")
        for name in ("test_outcome", "test_missing"):
            with self.assertRaises(ValueError):
                resolve_sympy_selectors(self.root, [name])
            self.assertIsNone(excerpt(self.root, name))
        with tempfile.TemporaryDirectory() as outside:
            dest = Path(outside) / "test_secret.py"
            dest.write_text("def test_secret(): pass\n")
            link = self.file.parent / dest.name
            link.symlink_to(dest)
            with self.assertRaises(ValueError):
                resolve_sympy_selectors(self.root, ["sympy/tests/test_secret.py:test_secret"])

    def test_frozen_gold_file_refines_ambiguous_display_without_relabelling(self):
        source = self.file.relative_to(self.root).as_posix()
        other = self.file.parent / "test_duplicate.py"
        other.write_text("def test_outcome(): pass\n")
        alias = "test_outcome"
        panel = developer_panel(self.native, [alias], changed_files=[source, "sympy/core/impl.py"])
        resolved = resolve_sympy_selectors(self.root, panel["sympy_selectors"], panel["changed_test_files"])
        self.assertEqual(resolved, {alias: source + "::" + alias})
        self.assertIn("assert 0 == 1", excerpt(self.root, alias, changed_files=[source]))
        for invalid in ([], ["../sympy/tests/test_examples.py"], [source, other.relative_to(self.root).as_posix()]):
            with self.assertRaises(ValueError):
                resolve_sympy_selectors(self.root, [alias], invalid)
        # A qualified selector in an unrelated file cannot widen a bare selector's scope.
        with self.assertRaises(ValueError):
            resolve_sympy_selectors(self.root, [alias, source + ":test_outcome_extra"], [])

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
        with patch("evalium.sympy_selectors.importlib.import_module", return_value=Mock(SymPyTests=Runner)), patch.dict(os.environ):
            obs = run_sympy_panel(panel, context, frame_filter, self.root)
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
        with patch("evalium.sympy_selectors.importlib.import_module",
                   return_value=Mock(SymPyTests=Mock())), patch.dict(os.environ):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                run_sympy_panel(panel, context, production_frames, self.root)
