"""An elapsed time in a runner's report is not an assertion operand."""

import subprocess
import sys
import unittest

import pytest

from evalium.discrimination.outcomes import outcome
from evalium.sandbox import reference_verdict
from evalium.worker.candidate import run_suite
from evalium.worker.coverage_metrics import TestBodyContext as BodyContext
from evalium.worker.runner_diagnostic import report


def observe(directory, mode="report"):
    class Sample(unittest.TestCase):
        def test_result(self):
            cmd = [sys.executable, "-m", "unittest", "test_child"]
            result = subprocess.run(cmd, text=True, capture_output=True, cwd=directory)
            if mode == "multiple":
                result = subprocess.run(cmd, text=True, capture_output=True, cwd=directory)
            text = result.stderr
            if mode == "operand":
                self.assertEqual(text, "", text)
            if mode == "edited":
                text += "extra"
            if mode == "custom":
                self.longMessage = False
            if mode == "other":
                self.assertEqual(result.returncode, 3, text)
            if mode == "chained":
                try:
                    raise ValueError("real cause")
                except ValueError:
                    self.assertEqual(result.returncode, 0, text)
            self.assertEqual(result.returncode, 0, msg=text)

    prior = sys.getprofile()
    row = run_suite(unittest.TestSuite([Sample("test_result")]), __file__, BodyContext())
    assert sys.getprofile() is prior
    assert row["status"] == "assertion_failure"
    return row


def child(directory, delay, reason="broken"):
    directory.mkdir()
    (directory / "test_child.py").write_text(
        "import time, unittest\n"
        "class Check(unittest.TestCase):\n"
        "    def test_one(self):\n"
        f"        time.sleep({delay})\n"
        f"        self.fail({reason!r})\n"
    )
    return directory


def verdict(*rows):
    return reference_verdict([event for row in rows for event in (
        dict(row, revision="base"), dict(test=row["test"], revision="head", status="passed")
    )], None)


def test_real_reports_keep_reasons_and_exact_digests(tmp_path):
    # Keep the absolute traceback path identical, including across changed causes.
    directory = child(tmp_path / "suite", 0)
    first = observe(directory)
    for delay, reason in [(0.04, "broken"), (0.04, "changed")]:
        path = directory / "test_child.py"
        path.write_text(path.read_text().replace("sleep(0)", f"sleep({delay})").replace("broken", reason))
        if reason == "broken":
            later = observe(directory)
        else:
            changed = observe(directory)
    assert first["failure_fingerprint"] != later["failure_fingerprint"]
    result = verdict(first, later)
    assert result["behavioral_candidate"]
    assert result["stability_evidence"] == {"scope": "runner-duration-v1", "distinct_messages": 2}
    assert outcome([first, later], first["test"]) == "rejected"
    assert not verdict(first, changed)["stable_flip"]
    assert outcome([first, changed], first["test"]) == "inconclusive"
    assert not verdict(first, dict(later, test_line=42))["stable_flip"]
    assert not verdict(first, dict(later, assertion_fingerprint="broken"))["stable_flip"]
    assert not verdict(first, {k: v for k, v in later.items() if k != "assertion_scope"})["stable_flip"]


@pytest.mark.parametrize("mode", ["operand", "multiple", "custom", "chained", "edited", "other"])
def test_nonstandard_diagnostics_keep_full_message_identity(tmp_path, mode):
    row = observe(child(tmp_path / "suite", 0), mode)
    assert "assertion_scope" not in row


def test_runner_footer_does_not_mask_times_in_body_or_asserted_values():
    def capture(text, *, code=1, module="pytest", other=None):
        return report(subprocess.CompletedProcess([sys.executable, "-m", module], code, text, other), 0.5)

    output = "\n===== ERRORS =====\n" + "X" * 4000 + "\n0.01s\n1 error in 0.05s\n"
    old = capture(output)
    later = capture(output.replace("0.05s", "0.07s"))
    assert old[1] != later[1] and old[2:] == later[2:]
    assert old[2:] != capture(output.replace("0.01s", "0.02s"))[2:]
    assert old[2:] != capture(output.replace("1 error", "2 errors"))[2:]
    assert old[2:] != capture(output.replace("X", "Y", 1))[2:]
    assert capture(output, code=0) is None
    assert capture(output, module="product") is None
    assert capture(output, other="more output") is None
    for invalid in ("1 error in 0.05s\n", output + "more", output.replace("0.05s", "9.00s")):
        assert capture(invalid) is None


def test_fabricated_report_without_live_process_is_not_trusted():
    class Sample(unittest.TestCase):
        def test_result(self):
            fake = subprocess.CompletedProcess([sys.executable, "-m", "pytest"], 2,
                                               "\n=== ERRORS ===\n1 error in 0.01s\n")
            run = subprocess.run
            self.assertEqual(fake.returncode, 0, fake.stdout)

    row = run_suite(unittest.TestSuite([Sample("test_result")]), __file__, BodyContext())
    assert row["status"] == "assertion_failure"
    assert "assertion_scope" not in row


def test_only_observed_working_directory_can_vary(monkeypatch):
    from evalium import failure_paths

    def capture(cwd, path, ordinal=0):
        monkeypatch.setattr(failure_paths, "_temp_directories", {cwd: ordinal})
        text = "\n=== ERRORS ===\nFailed: " + path + "\n1 error in 0.05s\n"
        result = subprocess.CompletedProcess([sys.executable, "-m", "pytest"], 1, text, None)
        return report(result, 0.5, cwd)[2:]

    a, b = "/tmp/tmp12345678", "/tmp/tmpabcdefgh"
    left = capture(a, a + "/first.py")
    assert left == capture(b, b + "/first.py")
    assert left != capture(b, b + "/first.py", ordinal=1)
    assert left != capture(b, b + "/second.py")
    assert left != capture(a, b + "/first.py")
    assert capture(a, a + "/first.py " + a + "/first.py") != capture(b, b + "/first.py " + a + "/first.py")
    assert capture(a, "/prefix" + a + "/first.py") != capture(b, "/prefix" + b + "/first.py")
