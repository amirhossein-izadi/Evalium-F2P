import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evalium.coverage import stable_coverage
from evalium.generation.prompts.rendering import prompt_manifest
from evalium.generation.refinement import RefinementSettings, SharedDraft, refine_arm
from evalium.generation.triage import writer_triage
from evalium.worker.candidate import load_candidate, run_suite
from evalium.worker.coverage_metrics import TestBodyContext


def _attempt(status, *, hits=(), measured=True, operands=None):
    head = {"revision": "head", "status": status, "test": "test_api",
            "test_body_coverage_measured": measured, "test_line": 12,
            "test_body_changed_lines": {"api.py": {"eligible": [1, 2], "hit": list(hits)}}}
    if operands:
        head["assertion_operands"] = operands
    return {"observations": [{"revision": "base", "status": "passed", "test": "test_api"}, head] * 2}


def test_worker_records_only_unittest_operand_types(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "import unittest\n"
        "class TestApi(unittest.TestCase):\n"
        "    def test_api(self):\n"
        "        self.assertEqual(['secret literal'], ('secret literal',))\n"
    )
    result = run_suite(load_candidate(candidate), str(candidate), TestBodyContext())
    assert result["status"] == "assertion_failure"
    assert result["in_test_body"]
    assert result["assertion_operands"] == {"left_type": "builtins.list", "right_type": "builtins.tuple"}
    assert "secret literal" not in json.dumps(result["assertion_operands"])


@pytest.mark.parametrize(
    "hits,measured,expected",
    [([1], True, "pass_on_both_reaches_change"),
     ([], True, "pass_on_both_misses_change"),
     ([], False, "pass_on_both")],
)
def test_pass_pass_triage_separates_measured_and_missing_coverage(hits, measured, expected):
    attempt = _attempt("passed", hits=hits, measured=measured)
    assert writer_triage(attempt, coverage_visible=True)["kind"] == expected
    blind = writer_triage(attempt, coverage_visible=False)
    assert blind["kind"] == "pass_on_both"
    assert "diagnostic_body_changed_lines" not in blind


def test_failed_assertion_coverage_is_diagnostic_only_and_types_must_repeat():
    operands = {"left_type": "builtins.list", "right_type": "builtins.tuple"}
    attempt = _attempt("assertion_failure", hits=[1], operands=operands)
    heads = attempt["observations"][1::2]
    assert stable_coverage(heads, "test_body_changed_lines") is None
    evidence = writer_triage(attempt, coverage_visible=True)
    assert evidence["assertion_operands"] == operands
    assert evidence["kind"] == "different_operand_types"
    assert evidence["diagnostic_body_changed_lines"] == {"stable_hits": 1, "eligible": 2}
    attempt["observations"][-1] = {**heads[-1], "test_line": 13}
    assert writer_triage(attempt, coverage_visible=False)["kind"] == "assertion_on_head"


def test_grounded_v3_fingerprints_both_additional_prompt_assets():
    before = prompt_manifest("testing", draft_access_context="grounded")["asset_sha256"]
    after = prompt_manifest("testing", draft_access_context="grounded_v3")["asset_sha256"]
    assert set(after) - set(before) == {"writer_triage.toml", "writer_secondary_scenario.md"}
    assert all(after[name] == value for name, value in before.items())


@pytest.mark.parametrize("eligible", [False, True])
def test_additional_scenario_waits_for_behavioral_draft(tmp_path, eligible):
    attempt = {**_attempt("passed"), "artifact": "candidate-1.py",
               "sha256": "fixture", "behavioral_candidate": eligible}
    draft = SharedDraft(attempt, "candidate-1.py", b"test source",
                        {"lines": {"targets": []}, "branches": {"targets": []}}, {}, None, [])
    branch = Mock()
    branch.id.hex = "fixture-conversation"
    source = Mock()
    source.fork.return_value = branch
    settings = RefinementSettings("legacy", "condition", 1, False, None, "structured",
                                  adaptive_writer=True)
    with patch("evalium.generation.refinement.run_turn"), patch("evalium.generation.refinement.save_usage"):
        refine_arm(source, SimpleNamespace(), None, tmp_path / "baseline", "baseline", draft, settings)
    prompt, = branch.send_message.call_args.args
    assert ("a different input family" in prompt) is eligible
    assert ("Draft repair evidence" in prompt) is not eligible
