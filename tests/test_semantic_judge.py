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
    def test_bare_names_do_not_count_but_qualified_and_tagged_markers_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            developer = root / "developer"
            panel = root / "panels" / "pr"
            trajectory = root / "models" / "m" / "pr" / "draft" / "trajectory"
            for directory in (developer, panel, trajectory):
                directory.mkdir(parents=True)
            (developer / "comparison.json").write_text(json.dumps([{"instance": "pr", "developer_tests": [
                "test_Function", "test_module.py::test_private",
                "test_hidden (module.tests.HiddenTest)",
            ]}]))
            (panel / "discrimination.json").write_text(json.dumps({"variants": [{"id": "delegate"}]}))
            event = trajectory / "event-1.json"
            event.write_text(json.dumps({"text": "delegate or test_Function or test_module.py::test_private_more"}))
            self.assertEqual(audit_experiment(root)["hits"], [])
            event.write_text(json.dumps({"text": 'variant_id="delegate" and test_module.py::test_private[a]'}))
            self.assertEqual({hit["kind"] for hit in audit_experiment(root)["hits"]},
                             {"developer_selector", "panel_variant_id"})
            event.write_text(json.dumps({"text": "module.tests.HiddenTest.test_hidden: failed"}))
            self.assertEqual([hit["token"] for hit in audit_experiment(root)["hits"]],
                             ["module.tests.HiddenTest.test_hidden"])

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

    def test_orphan_candidate_has_insufficient_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "candidate-1.py").write_text("assert public() == 7\n")
            self.assertEqual(audit_experiment(root)["status"], "insufficient_evidence")


class JudgeIsolationTests(unittest.TestCase):
    def test_unreviewable_source_and_invalid_response_keep_distinct_reasons(self):
        from unittest.mock import Mock, patch

        from evalium.semantic_judge import judge_experiment

        item = {"instance": "pr", "base_failure": {"exception": "AssertionError"}}
        packet = {"problems": {"pr": {"issue": "One issue.", "production_diff": ""}},
                  "items": {"bad_source": {**item, "source": "("},
                            "bad_response": {**item, "source": "def test_item(): pass"}}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "review").mkdir()
            provider = Mock(model="offline", token_rate=lambda _: None)
            with (patch("evalium.semantic_judge.validated_packet", return_value=(packet, {"packet_id": "p"})),
                  patch("evalium.semantic_judge.create_model", return_value=Mock(metrics=None, _dispatches=[])),
                  patch("evalium.semantic_judge.build_checklist", return_value={
                      "status": "ok", "scenarios": [], "blind_expected": ""}),
                  patch("evalium.semantic_judge._call", return_value=(None, None)) as call):
                report = judge_experiment(tmp, provider)
            call.assert_called_once()
            ballot = json.loads((Path(tmp) / "review/judge-ballot.json").read_text())["ratings"]
            self.assertNotEqual(ballot["bad_source"]["rationale"], ballot["bad_response"]["rationale"])
            self.assertEqual(report["unrated_by_reason"], {"invalid_response": 1, "unreviewable_source": 1})

    def test_rating_transport_is_origin_invariant_and_scoped_to_item_pr(self):
        from unittest.mock import Mock, patch
        from evalium.semantic_judge import judge_experiment

        problems, items = {}, {}
        for pr in ("first", "second"):
            problems[pr] = {"issue": pr, "production_diff": f"patch for {pr}"}
            for owner in ("developer", "generated"):
                name = f"{owner}_{pr}"
                items[name] = {"source": f"def test_{name}(self):\n    # owner {owner}\n    assert run() == 3",
                               "base_failure": {"exception": "AssertionError", "message": name},
                               "instance": pr, "origin": owner, "arm": name}
        checklist = {"status": "ok", "scenarios": [], "blind_expected": "three"}
        seen = []
        def transport(llm, prompt, payload, tool):
            seen.append(payload)
            return None, None

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "review").mkdir()
            provider = Mock(model="deepseek", token_rate=lambda _: None)
            with patch("evalium.semantic_judge.validated_packet", return_value=(
                    {"problems": problems, "items": items}, {"packet_id": "p"})), \
                 patch("evalium.semantic_judge.create_model", return_value=Mock(metrics=None, _dispatches=[])), \
                 patch("evalium.semantic_judge.build_checklist", return_value=checklist), \
                 patch("evalium.semantic_judge._call", side_effect=transport):
                judge_experiment(tmp, provider)
        self.assertEqual(len(seen), 4)
        for pr in problems:
            first, second = [p for p in seen if p["issue"] == pr]
            self.assertEqual(first, second)
            self.assertEqual(first["production_diff"], problems[pr]["production_diff"])
            self.assertEqual(set(first), {"issue", "production_diff", "blind_expected", "scenario_checklist",
                                          "test_source", "base_exception"})
            self.assertNotRegex(json.dumps(first), "developer|generated|contrast|baseline")


class TraceInventoryTests(unittest.TestCase):
    def test_complete_no_submission_then_deleted_truncated_and_unreadable_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(rel, obj):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(obj))
                return path

            write("experiment.json", {"models": [{"label": "m", "model": "writer"}], "instances": ["pr"],
                                      "panel_hashes": {}, "contrast": "off"})
            arms = ["baseline", "guided"]
            write("models/m/cohort.json", {"model": "writer", "instances": ["pr"], "arms": arms})
            write("models/m/pr/result.json", {"instance": "pr", "runs":
                  [{"arm": arm, "status": "no_shared_draft"} for arm in arms]})
            stage = "models/m/pr/draft/"
            cid = "a" * 32
            write(stage + "usage.json", {"sdk_turns": [{"conversation_id": cid,
                                                        "start_event_index": 1, "event_count": 1}]})
            trace = stage + "trajectory/" + cid
            write(trace + "/base_state.json", {"id": cid, "leaf_event_id": "two"})
            event = write(trace + "/events/event-00000-one.json", {"id": "one"})
            last = write(trace + "/events/event-00001-two.json", {"id": "two", "parent_id": "one"})
            trace_only = audit_experiment(root)
            self.assertEqual(trace_only["status"], "insufficient_evidence")
            self.assertFalse(trace_only["developer_markers_checked"])
            self.assertEqual(trace_only["developer_scope"]["pr"]["status"], "insufficient_evidence")
            write("developer/comparison.json", [{"instance": "pr", "developer_tests": ["test.py::test_hidden"]}])
            self.assertEqual(audit_experiment(root)["status"], "clean")
            event.unlink()
            self.assertEqual(audit_experiment(root)["status"], "insufficient_evidence")
            event.write_text('{"id":"one"}')
            last.write_bytes(b"\xff")
            result = audit_experiment(root)
            self.assertEqual(result["status"], "insufficient_evidence")
            self.assertEqual(result["scanned_files"], 2)
            last.write_text('{"id":"two", "text":"FAIL_TO_PASS"}')
            (root / "models/m/cohort.json").unlink()
            self.assertEqual(audit_experiment(root)["status"], "findings")
