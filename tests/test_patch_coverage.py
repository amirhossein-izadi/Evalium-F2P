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
        self.check_scopes(self.observe_file())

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

    def test_failed_subtest_cannot_be_a_head_pass(self):
        self.candidate.write_text(CANDIDATE.replace('self.assertEqual(answer(True), "yes")',
                                                    'with self.subTest():\n            self.fail("wrong")'))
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
