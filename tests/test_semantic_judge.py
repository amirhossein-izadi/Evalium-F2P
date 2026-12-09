import json
from pathlib import Path
import tempfile
import unittest

from evalium.leakage import audit_experiment
from evalium.semantic_judge import parse_checklist, parse_rating


class SemanticJudgeTests(unittest.TestCase):
    def test_checklist_requires_issue_line_evidence(self):
        lines = ["Binary bodies must be preserved.", "Other text follows."]
        valid = {"scenarios": [{"id": "S1", "evidence_line": 1, "observable": "prepared body",
                                "trigger": "non-ASCII bytes body", "expected": "exact bytes preserved"}],
                 "blind_expected": "Bytes bodies are preserved verbatim."}
        result = parse_checklist(valid, lines)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["scenarios"][0]["evidence"], lines[0])
        invalid = {**valid, "scenarios": [{**valid["scenarios"][0], "evidence_line": 9}]}
        self.assertEqual(parse_checklist(invalid, lines)["status"], "unsupported_quote")

    def test_rating_rubric_values_are_enforced(self):
        valid = {"relation": "direct", "expectation_basis": "issue",
                 "failure_cause": "intended_behavior", "behaviors": ["body preserved"],
                 "scenario_ids": ["S1"], "rationale": "The assertion checks the required body.",
                 "confidence": 0.9}
        self.assertIsNotNone(parse_rating(valid))
        self.assertIsNone(parse_rating({**valid, "relation": "strong"}))
        self.assertIsNone(parse_rating("not json"))


class LeakageAuditTests(unittest.TestCase):
    def test_developer_selector_in_trajectory_is_a_finding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "developer").mkdir()
            (root / "developer" / "comparison.json").write_text(json.dumps([{
                "instance": "toy",
                "developer_tests": ["tests/test_x.py::TestX::test_secret_behavior"],
                "review_sources": {"tests/test_x.py::TestX::test_secret_behavior":
                                   "def test_secret_behavior():\n    assert hidden_helper() == 42424242\n"},
            }]))
            trajectory = root / "models" / "m" / "toy" / "draft" / "trajectory" / "abc"
            trajectory.mkdir(parents=True)
            (trajectory / "event-1.json").write_text(json.dumps(
                {"note": "saw tests/test_x.py::TestX::test_secret_behavior in a hidden test"}))
            clean = root / "models" / "m" / "toy" / "draft"
            (clean / "candidate-1.py").write_text("assert public() == 7\n")
            report = audit_experiment(root)
            self.assertEqual(report["status"], "findings")
            self.assertTrue(any(hit["kind"] == "developer_selector" for hit in report["hits"]))

    def test_clean_tree_has_no_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "candidate-1.py").write_text("assert public() == 7\n")
            self.assertEqual(audit_experiment(root)["status"], "clean")
