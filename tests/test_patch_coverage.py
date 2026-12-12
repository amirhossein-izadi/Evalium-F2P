"""Synthetic patch coverage checks, independent of Docker, providers, and benchmark PRs."""
from contextlib import chdir, redirect_stdout
from importlib.util import find_spec
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from evalium.coverage import stable_coverage
from evalium.sandbox import added_lines


ROOT = Path(__file__).resolve().parents[1]
WHEEL = ROOT / ".evalium-cache/coverage-7.6.12.whl"
PRODUCT = """\
IMPORTED = True
def answer(condition):
    if condition:
        return "yes"
    return "no"
"""
CANDIDATE = """\
import unittest
from coverage_sample import answer

class Cases(unittest.TestCase):
    def setUp(self):
        answer(False)

    def test_answer(self):
        self.assertEqual(answer(True), "yes")
"""


@unittest.skipUnless(WHEEL.exists() or find_spec("coverage"), "worker's pinned coverage.py is required")
class WorkerCoverageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.enterContext(patch.object(sys, "path", [str(WHEEL), str(self.root), *sys.path]))
        from evalium.worker.observe import observe
        self.observe = observe
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.dict("os.environ"))
        (self.root / "coverage_sample.py").write_text(PRODUCT)
        self.candidate = self.root / "test_patch_sample.py"
        self.candidate.write_text(CANDIDATE)
        self.changed = {"coverage_sample.py": [1, 2, 3, 4, 5]}

    def observe_file(self, mode="candidate", panel=()):
        return self.observe(mode, panel, self.changed, self.root, self.candidate)

    def check_scopes(self, observation):
        self.assertEqual(observation["status"], "passed", observation)
        self.assertEqual(observation["changed_lines"]["coverage_sample.py"]["hit"], [1, 2, 3, 4, 5])
        self.assertEqual(observation["test_body_changed_lines"]["coverage_sample.py"]["hit"], [3, 4])
        self.assertEqual(observation["changed_branches"]["coverage_sample.py"]["hit"], [[3, 4], [3, 5]])
        self.assertEqual(observation["test_body_changed_branches"]["coverage_sample.py"],
                         {"eligible": [[3, 4], [3, 5]], "hit": [[3, 4]]})

    def test_candidate_excludes_import_and_setup_hits_from_body(self):
        observation = self.observe_file()
        self.check_scopes(observation)
        self.assertEqual(observation["test_body_entries"]["coverage_sample.py"], [2])

    def test_missing_coverage_leaves_candidate_and_panel_verdicts_available(self):
        with patch("evalium.worker.observe._COVERAGE_ERROR", "Coverage wheel unavailable"):
            result = self.observe_file("combined", panel=["test_patch_sample.py::Cases::test_answer"])
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["panel"]["status"], "passed")
        self.assertFalse(result["coverage_measured"])
        self.assertFalse(result["test_body_coverage_measured"])
        self.assertNotIn("changed_lines", result)
        self.assertEqual(result["coverage_error"], "Coverage wheel unavailable")

    def test_shared_method_decorator_does_not_attribute_setup_to_test(self):
        decorated = CANDIDATE.replace("class Cases", """\
from functools import wraps
def shared(method):
    @wraps(method)
    def wrapped(*args):
        return method(*args)
    return wrapped

class Cases""")
        self.candidate.write_text(decorated.replace("    def setUp", "    @shared\n    def setUp")
                                  .replace("    def test_answer", "    @shared\n    def test_answer"))
        self.check_scopes(self.observe_file())

    @unittest.skipUnless(find_spec("pytest"), "local pytest is required")
    def test_pytest_unittest_and_native_functions_have_comparable_body_scope(self):
        with self.candidate.open("a") as source:
            source.write("""
import pytest

@pytest.fixture
def configured():
    answer(False)

def test_native(configured):
    assert answer(True) == "yes"
""")
        targets = ["test_patch_sample.py::Cases::test_answer", "test_patch_sample.py::test_native"]
        with redirect_stdout(io.StringIO()):
            result = self.observe_file("panel", targets)
        self.check_scopes(result)
        self.assertEqual(set(result["calls"]), set(targets))

    def test_unimported_file_and_function_exit_stay_in_denominator(self):
        (self.root / "unloaded.py").write_text("def f(x):\n    if x:\n        return 1\n")
        self.changed = {"unloaded.py": [2]}
        result = self.observe_file()
        self.assertEqual(result["test_body_changed_lines"]["unloaded.py"], {"eligible": [2], "hit": []})
        self.assertEqual(result["test_body_changed_branches"]["unloaded.py"],
                         {"eligible": [[2, -1], [2, 3]], "hit": []})

    def test_unmeasurable_source_preserves_passing_behavioral_outcome(self):
        (self.root / "unloaded.py").write_text("def this is invalid")
        self.changed = {"unloaded.py": [1]}
        result = self.observe_file()
        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["coverage_measured"])
        self.assertIn("coverage_error", result)
        self.assertIsNone(stable_coverage([result]))

    def test_command_panel_reports_unmeasured(self):
        result = self.observe_file("panel", {"command": [sys.executable, "-c", "print('Ran 2 tests')"],
                                              "family": "django"})
        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["coverage_measured"])
        self.assertIsNone(stable_coverage([result], "changed_branches"))

    def write_subtests(self, body, extra=""):
        from textwrap import indent

        self.candidate.write_text(
            "import unittest\nclass Cases(unittest.TestCase):\n    def test_answer(self):\n" +
            indent(body + "\n", "        ") + indent(extra, "    ")
        )

    def test_tempfile_directory_identity_is_normalized_in_assertion_but_not_its_contents(self):
        from evalium.sandbox import reference_verdict

        source = ('import tempfile\nwith tempfile.TemporaryDirectory(dir="/tmp") as folder:\n'
                  '    self.assertNotIn("duplicate term", "\\x1b[91m" + folder + '
                  '"/known/input.rst:8: duplicate term")')
        self.write_subtests(source)
        first, second = self.observe_file(), self.observe_file()
        self.assertNotEqual(first["detail"], second["detail"])
        before = [dict(r, revision="base") for r in (first, second)]
        head = {"status": "passed", "test": first["test"], "revision": "head"}
        self.assertTrue(reference_verdict(before + [head, head], None)["behavioral_candidate"])
        self.write_subtests(source.replace("input.rst:8", "input.rst:11"))
        before[-1] = dict(self.observe_file(), revision="base")
        self.assertFalse(reference_verdict(before + [head, head], None)["stable_flip"])

    def test_failure_fingerprint_preserves_distinct_messages(self):
        from evalium.discrimination.outcomes import outcome
        from evalium.sandbox import reference_verdict

        for suffix in ("x" * 4000, "\nAssertionError: quoted example"):
            with self.subTest(suffix_length=len(suffix)):
                messages = ("wrong expected value" + suffix, "wrong output type" + suffix)
                observations = []
                for message in messages:
                    self.write_subtests("self.fail(" + repr(message) + ")")
                    observations.append(dict(self.observe_file(), revision="base"))
                first, second = observations
                self.assertNotEqual(first["failure_fingerprint"], second["failure_fingerprint"])
                if len(suffix) > 3500:
                    self.assertEqual(first["detail"], second["detail"])
                head = {"status": "passed", "test": first["test"], "revision": "head"}
                self.assertFalse(reference_verdict(observations + [head, head], None)["stable_flip"])
                self.assertEqual(outcome(observations, first["test"]), "inconclusive")
                self.assertEqual(outcome([first, first], first["test"]), "rejected")
                legacy = {key: value for key, value in first.items() if key != "failure_fingerprint"}
                self.assertFalse(reference_verdict([legacy, first, head, head], None)["stable_flip"])

    def test_tempfile_directory_identity_is_normalized_in_subtests(self):
        self.write_subtests('import tempfile\nwith tempfile.TemporaryDirectory(dir="/tmp") as folder:\n'
                            '    with self.subTest(path=folder + "/input.rst"):\n'
                            '        self.fail(folder + "/input.rst:8: duplicate term")')
        first, second = self.observe_file(), self.observe_file()
        self.assertNotEqual(first["detail"], second["detail"])
        self.assertEqual(first["subtest_failure_digest"], second["subtest_failure_digest"])

    def test_exception_notes_distinguish_failures_in_candidate_and_subtests(self):
        from textwrap import indent

        from evalium.sandbox import reference_verdict

        for subtest in (False, True):
            with self.subTest(subtest=subtest):
                failures = []
                for note in ("state A", "another state B"):
                    body = f"error = AssertionError('same assertion')\nerror.add_note({note!r})\nraise error"
                    self.write_subtests("with self.subTest():\n" + indent(body, "    ") if subtest else body)
                    failures.append(dict(self.observe_file(), revision="base"))
                first, second = failures
                self.assertNotEqual(first["failure_fingerprint"], second["failure_fingerprint"])
                if subtest:
                    self.assertNotEqual(first["subtest_failure_digest"], second["subtest_failure_digest"])
                head = {"status": "passed", "test": first["test"], "revision": "head"}
                self.assertTrue(reference_verdict([first, first, head, head], None)["stable_flip"])
                self.assertFalse(reference_verdict([first, second, head, head], None)["stable_flip"])

    def test_same_named_exceptions_from_different_modules_do_not_repeat(self):
        from evalium.sandbox import reference_verdict

        observations = []
        for module in ("first", "second"):
            self.write_subtests(f"raise type('Problem', (ValueError,), {{'__module__': {module!r}}})('same message')")
            observations.append(dict(self.observe_file(), revision="base"))
        first, second = observations
        self.assertEqual(first["exception"], second["exception"])
        self.assertEqual(first["failure_fingerprint"], second["failure_fingerprint"])
        self.assertEqual([first["exception_type"], second["exception_type"]], ["first.Problem", "second.Problem"])
        head = {"status": "passed", "test": first["test"], "revision": "head"}
        self.assertTrue(reference_verdict([first, first, head, head], None)["stable_flip"])
        self.assertFalse(reference_verdict([first, second, head, head], None)["stable_flip"])
        legacy = {key: value for key, value in first.items() if key != "exception_type"}
        self.assertTrue(reference_verdict([legacy, legacy, head, head], None)["stable_flip"])

    def test_single_subtest_preserves_parent_id_and_actual_assertion_in_body(self):
        self.write_subtests('with self.subTest():\n    self.fail("wrong")')
        failure = self.observe_file()
        self.assertEqual(failure["status"], "assertion_failure")
        self.assertTrue(failure["in_test_body"])
        self.assertEqual(failure["test"], "test_candidate.Cases.test_answer")
        self.assertEqual(failure["subtest_failure_count"], 1)
        self.assertEqual(failure["test_line"], 5)
        self.assertIn("AssertionError: wrong", failure["detail"])

    def test_multiple_subtests_require_matching_failed_parameters_across_replays(self):
        from evalium.discrimination.outcomes import outcome
        from evalium.sandbox import reference_verdict

        # Equal messages and source lines distinguish only the failing parameters.
        body = ('from pathlib import Path\nfor value in ("a", "b", "c"):\n'
                '    with self.subTest(value=value):\n'
                '        self.assertTrue(value not in Path("failed").read_text(), "wrong")')
        self.write_subtests(body)
        chosen = self.root / "failed"
        chosen.write_text("ab")
        first, second = self.observe_file(), self.observe_file()
        chosen.write_text("ac")
        different = self.observe_file()
        chosen.write_text("")
        head = self.observe_file()
        self.assertEqual(head["status"], "passed")
        self.assertEqual(first["subtest_failure_count"], 2)
        self.assertEqual(first["subtest_failures"][0]["message"], different["subtest_failures"][0]["message"])
        self.assertEqual(first["subtest_failure_digest"], second["subtest_failure_digest"])
        self.assertNotEqual(first["subtest_failure_digest"], different["subtest_failure_digest"])
        for repeated, expected in ((second, True), (different, False)):
            pair = [first, repeated]
            verdict = reference_verdict([dict(r, revision="base") for r in pair] +
                                        [dict(head, revision="head")] * 2, object())
            self.assertEqual(verdict["behavioral_candidate"], expected)
            self.assertEqual(outcome(pair, first["test"]), "rejected" if expected else "inconclusive")

    def test_mixed_subtest_failures_skips_and_fixture_errors_remain_unattributed(self):
        failure = 'with self.subTest(case=1):\n    self.fail("wrong")'
        for body, extra in (
            (failure + '\nwith self.subTest(case=2):\n    raise TypeError("bad fixture")', ""),
            (failure + '\nwith self.subTest(case=2):\n    self.skipTest("skipped")', ""),
            (failure, 'def tearDown(self):\n    self.fail("fixture")'),
            ("pass", 'def setUp(self):\n    with self.subTest():\n        self.fail("fixture")'),
            (failure + '\nself.fail("outside subtest")', ""),
        ):
            with self.subTest(body=body, extra=extra):
                self.write_subtests(body, extra)
                self.assertEqual(self.observe_file()["status"], "nonstandard_outcome")


class PatchCoverageTests(unittest.TestCase):
    def test_stable_arcs_require_matching_denominators_and_passing_measured_replays(self):
        branches = {"f.py": {"eligible": [[2, -1], [2, 3]], "hit": [[2, -1], [2, 3]]}}
        first = {"status": "passed", "test_body_changed_branches": branches}
        second = {"status": "passed", "test_body_changed_branches": {
            "f.py": {"eligible": [[2, -1], [2, 3]], "hit": [[2, 3]]}}}
        self.assertEqual(stable_coverage([first, second], "test_body_changed_branches"),
                         second["test_body_changed_branches"])
        for observation in (
            {"status": "passed"}, {**second, "status": "error"}, {**second, "coverage_measured": False},
            {**second, "test_body_coverage_measured": False},
            {**second, "test": "test_replaced"}, {**second, "calls": {"test_param[2]": "passed"}},
            {**second, "test_body_changed_branches": {"f.py": {"eligible": [[2, 3]], "hit": [[2, 3]]}}},
        ):
            self.assertIsNone(stable_coverage([first, observation], "test_body_changed_branches"))

    def test_changed_paths_exclude_test_artifacts_and_documentation(self):
        paths = ["pkg/core.py", "django/test/client.py", "tests.py", "test_example.py", "a_test.py",
                 "pkg/conftest.py", "pkg/tests/fixtures.py", "docs/conf.py"]
        diff = "".join(f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+x = 1\n"
                       for path in paths)
        self.assertEqual(added_lines(diff), {"pkg/core.py": [1], "django/test/client.py": [1]})
