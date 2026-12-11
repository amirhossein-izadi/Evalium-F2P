"""Verify exact identities using real unittest verbose output and synthetic developer tests."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from evalium.developer_selectors import (
    developer_panel, django_label, django_result, django_source_selector, selector_observations,
)
from evalium.native_runner.selectors import resolve_unittest_labels, unittest_source_selector


NATIVE = {"family": "django", "command": ["python", "./tests/runtests.py", "--verbosity", "2",
                                         "--settings=test_sqlite", "--parallel", "1", "preexisting.Case.test_old"]}
PASS = "test_good (app.tests.Case)"
FAIL = "test_bad (app.tests.Case)"
ERROR = "test_error (app.tests.Case)"
FIXTURE = "test_other (app.tests.Fixture)"
SKIP = "test_skip (app.tests.Case)"


class DeveloperSelectorsTests(unittest.TestCase):
    def test_pinned_recipe_diagnostics_and_python_module_runner(self):
        from unittest.mock import patch

        from evalium.panels import runner

        recipes = {"example/project": {"1": {"test_cmd": "WARN=ignore python3 -m pytest -rA"},
                                      "2": {"test_cmd": "pytest && true"}}}
        with patch("swebench.harness.constants.MAP_REPO_VERSION_TO_SPECS", recipes):
            row = {"repo": "example/project", "version": "1"}
            self.assertEqual(runner(row), ("pytest", ["pytest", "-rA"], {"WARN": "ignore"}))
            with self.assertRaisesRegex(ValueError, "Unsupported test runner.*no panel adapter"):
                runner({**row, "version": "2"})
            with self.assertRaisesRegex(ValueError, "No supported test command"):
                runner({**row, "version": "3"})

    def test_existing_django_panel_proposes_and_checks_one_exact_node(self):
        from evalium.panels import proposals

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "tests" / "app"
            package.mkdir(parents=True)
            (package / "tests.py").write_text("class SmallTests:\n    def test_value(self):\n        pass\n")
            panel, = proposals({"repo": "django/django", "version": "3.2", "patch": "",
                                "problem_statement": "Check the value."}, root)
            target = "tests/app/tests.py::SmallTests::test_value"
            self.assertEqual(panel["django_selectors"], {target: "app.tests.SmallTests.test_value"})
            self.assertEqual(panel["command"][-1], panel["django_selectors"][target])
            summary = "Ran 1 test in 0.000s\n\nOK\n"
            self.assertEqual(django_result(summary, 0, panel["django_selectors"])["calls"], {})
            valid = "test_value (app.tests.SmallTests) ... ok\n" + summary
            self.assertEqual(django_result(valid, 0, panel["django_selectors"])["calls"], {target: "passed"})

    def test_only_exact_explicit_selectors_replace_the_control(self):
        panel = developer_panel(NATIVE, [PASS, FAIL])
        self.assertEqual(panel["command"], [*NATIVE["command"][:-1], "app.tests.Case.test_good",
                                            "app.tests.Case.test_bad"])
        self.assertEqual(django_label("test_good (app.tests.Case.test_good)"), django_label(PASS))
        for invalid in ([PASS, PASS], [PASS, "test_good (app.tests.Case.test_good)"], ["--version"],
                        ["test_wrong (../app.Case)"], ["test_wrong (app.Case) suffix"]):
            self.assertIsNone(developer_panel(NATIVE, invalid))
        self.assertIsNone(developer_panel({"family": "django", "command": ["runtests.py", "2"]}, [PASS]))
        self.assertIsNone(developer_panel({"family": "tox"}, [PASS]))
        pytest = {"pytest": ["old.py::test_old"], "options": ["-x"]}
        self.assertEqual(developer_panel(pytest, ["new.py::test_new"])["pytest"], ["new.py::test_new"])
        self.assertIsNone(developer_panel(pytest, ["../x.py::test_new"]))

    def test_sphinx_current_env_tox_keeps_exact_developer_pytest_ids(self):
        native = {"family": "tox", "command": ["python", "-m", "tox", "--current-env",
                                               "-epy39", "--", "tests/test_old.py::test_old"],
                  "env": {"PYTHONWARNINGS": "default"}}
        target = "tests/test_domain_std.py::test_glossary[param]"
        self.assertEqual(developer_panel(native, [target]),
                         {"pytest": [target], "options": [], "env": native["env"]})
        self.assertIsNone(developer_panel(native, ["../x.py::test_new"]))
        self.assertIsNone(developer_panel(native, ["tests/test_old.py"]))
        self.assertEqual(native["command"][-1], "tests/test_old.py::test_old")

    def test_banner_extra_nodes_duplicate_nodes_and_truncated_run_abstain(self):
        mapping = {PASS: django_label(PASS)}
        line = PASS + " ... ok\n"
        summary = "Ran 1 test in 0.010s\n\nOK\n"
        for output, code in ((summary, 0), (line, 0), (line + summary, 1),
                             (line + line + summary, 0), (line + FAIL + " ... ok\n" + summary, 0),
                             (PASS + " extra ... ok\n" + summary, 0),
                             (PASS + " ... FAIL\n" + summary, 0),
                             (PASS + " ... skipped 'offline'\n" + summary, 0)):
            result = django_result(output, code, mapping)
            self.assertFalse(result["coverage_measured"])
            self.assertEqual(result["status"], "panel_failure")
            self.assertEqual(result["calls"], {})

    def test_verbose_real_runner_classifies_body_failures_fixture_error_and_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "tests" / "app"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")
            (package / "tests.py").write_text('''\
import unittest
class Case(unittest.TestCase):
    def test_good(self):
        """A passing behavior."""
    def test_bad(self):
        self.assertEqual(1, 2)
    def test_error(self):
        raise ValueError("body error")
    @unittest.skip("unavailable")
    def test_skip(self):
        pass
class Fixture(unittest.TestCase):
    def setUp(self):
        self.fail("fixture failure")
    def test_other(self):
        pass
''')
            self.assertEqual(django_source_selector(root, PASS), "tests/app/tests.py::Case::test_good")
            selectors = [PASS, FAIL, ERROR, FIXTURE, SKIP]
            mapping = developer_panel(NATIVE, selectors)["unittest_selectors"]
            command = [sys.executable, "-m", "unittest", "-v"]
            def run(labels):
                proc = subprocess.run([*command, *labels.values()], cwd=root / "tests", text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                return django_result(proc.stdout, proc.returncode, labels)
            result = run(mapping)
            self.assertEqual(result["calls"], {PASS: "passed", FAIL: "failed", ERROR: "failed",
                                               FIXTURE: "error", SKIP: "skipped"}, result)
            self.assertEqual(result["call_failures"][FAIL]["exception"], "AssertionError")
            self.assertEqual(result["call_failures"][ERROR]["exception"], "ValueError")
            self.assertEqual(result["setup_or_teardown_errors"], [FIXTURE])
            self.assertEqual(run({PASS: mapping[PASS]})["status"], "passed")

    def test_source_resolution_cannot_follow_a_symlink_outside_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "repo"
            (root / "tests").mkdir(parents=True)
            (parent / "outside.py").write_text("raise AssertionError")
            (root / "tests" / "module.py").symlink_to(parent / "outside.py")
            self.assertIsNone(django_source_selector(root, "test_good (module.Case)"))

    def test_native_aliases_bind_exact_ids_in_the_runner_search_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "spec"
            tests.mkdir()
            filename = "spec/checks.py"
            (root / filename).write_text('''\
import unittest
class Contract(unittest.TestCase):
    def test_exact(self):
        """The public contract stays the same.
        More details about how it stays the same.
        """
        self.fail("test failure")

    def test_other(self):
        """A different test should not run."""
        pass
''')
            description = "The public contract stays the same."
            labels = resolve_unittest_labels([description], root, [filename], search_root="spec")
            canonical = "checks.Contract.test_exact"
            self.assertEqual(labels, {description: canonical})
            self.assertEqual(unittest_source_selector(root, canonical, search_root="spec"),
                             filename + "::Contract::test_exact")
            self.assertIsNone(resolve_unittest_labels([description], root, [], search_root="spec"))
            self.assertIsNone(resolve_unittest_labels(
                [description, "test_exact (checks.Contract)"], root, [filename], search_root="spec"
            ))
            (tests / "other.py").write_text((root / filename).read_text())
            self.assertIsNone(resolve_unittest_labels(
                [description], root, [filename, "spec/other.py"], search_root="spec"
            ))

    def test_structured_runner_keeps_exact_ids_and_subtests_without_verbose_output(self):
        from unittest.mock import patch

        from evalium.native_runner.unittest_results import run_unittest_panel
        from evalium.worker.coverage_metrics import TestBodyContext
        from evalium.worker.trace_access import run_native

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules):
            root = Path(tmp)
            script = root / "runner.py"
            script.write_text('''\
import os
import unittest

class Contract(unittest.TestCase):
    def test_ok(self):
        os.environ["EVALIUM_FIXTURE_SCOPE"] = "runner only"

    def test_subtests(self):
        for value in (0, 1):
            with self.subTest(value=value):
                self.assertEqual(value, 2)

    def test_not_selected(self):
        raise AssertionError("must not be executed")

    def test_partial_skip(self):
        with self.subTest(case="optional"):
            self.skipTest("optional")
        with self.subTest(case="available"):
            self.assertEqual(1, 1)

    def test_failure_and_skip(self):
        with self.subTest(case="optional"):
            self.skipTest("optional")
        with self.subTest(case="available"):
            self.fail("observed failure")

    @unittest.skip("whole test skipped")
    def test_whole_skip(self):
        pass

unittest.main(module=None, verbosity=0)
''')
            labels = {"valid behavior": "__main__.Contract.test_ok", "repeatable case": "__main__.Contract.test_subtests"}
            command = [sys.executable, str(script), *labels.values()]
            panel = {"unittest_selectors": labels}
            result = run_unittest_panel(panel, TestBodyContext(),
                                        lambda: run_native(command, dict(os.environ), root=root))
            self.assertEqual(result.get("calls"), {"valid behavior": "passed", "repeatable case": "failed"}, result)
            failure = result["call_failures"]["repeatable case"]
            self.assertTrue(failure["in_test_body"])
            self.assertEqual(failure["subtest_failure_count"], 2)
            self.assertTrue(failure["subtest_failure_digest"])
            self.assertNotIn("EVALIUM_FIXTURE_SCOPE", os.environ)

            wrong = [sys.executable, str(script), "__main__.Contract.test_not_selected"]
            result = run_unittest_panel(panel, TestBodyContext(),
                                        lambda: run_native(wrong, dict(os.environ), root=root))
            self.assertEqual(result["status"], "incomplete_runner_evidence")

            mixed = {name: f"__main__.Contract.test_{name}"
                     for name in ("partial_skip", "failure_and_skip", "whole_skip")}
            command = [sys.executable, str(script), *mixed.values()]
            result = run_unittest_panel({"unittest_selectors": mixed}, TestBodyContext(),
                                        lambda: run_native(command, dict(os.environ), root=root))
            self.assertEqual(result["calls"], {
                "partial_skip": "subtest_skipped", "failure_and_skip": "failed", "whole_skip": "skipped",
            })
            self.assertEqual(result["skipped_subtests"], {"partial_skip": 1, "failure_and_skip": 1})
            self.assertEqual(result["call_failures"]["failure_and_skip"]["exception"], "AssertionError")
            self.assertEqual(selector_observations([result], "failure_and_skip")[0]["status"], "subtest_skipped")
