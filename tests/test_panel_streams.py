"""A native unittest report must be complete on one stream."""
import subprocess
import sys

import pytest

from evalium.developer_selectors import unittest_command_result
from evalium.worker.panel import run_native_panel

LABELS = {"check": "pkg.Case.test_item"}
ROW = "test_item (pkg.Case) ... ok\n"
TOTAL = "Ran 1 test in 0.01s\n\nOK\n"
REPORT = ROW + TOTAL


@pytest.mark.parametrize("stdout,stderr", [("initializing\n", REPORT), (REPORT, "application log\n")])
def test_selector_does_not_depend_on_log_stream(stdout, stderr):
    result = unittest_command_result(subprocess.CompletedProcess([], 0, stdout, stderr), LABELS)
    assert result["calls"] == {"check": "passed"} and result["status"] == "passed"


@pytest.mark.parametrize("stdout,stderr,code", [
    (REPORT, REPORT, 0), (ROW, TOTAL, 0), ("", TOTAL, 0), ("", REPORT, 1),
    ("", ROW + REPORT, 0), ("", REPORT.replace("test_item", "test_other"), 0),
    ("", ROW.replace("ok", "skipped 'no fixture'") + TOTAL.replace("OK", "OK (skipped=1)"), 0),
    ("", REPORT.replace(" ... ok", " ... setting up\nok"), 0),
])
def test_no_success_from_partial_conflicting_or_skipped_report(stdout, stderr, code):
    result = unittest_command_result(subprocess.CompletedProcess([], code, stdout, stderr), LABELS)
    assert result["status"] == "panel_failure"


def test_real_subprocess_writing_between_selector_and_outcome():
    script = (
        "import sys\n"
        "print('test_item (pkg.Case) ... ', file=sys.stderr, end='', flush=True)\n"
        "print('initializing', flush=True)\n"
        "print('ok\\nRan 1 test in 0.01s\\n\\nOK', file=sys.stderr)\n"
    )
    panel = dict(family="django", command=[sys.executable, "-c", script], django_selectors=LABELS)
    outcome = run_native_panel(panel, inline=False, body_context=None)
    assert outcome["result_stream"] == "stderr" and outcome["status"] == "passed"
