"""An exclusive kill requires paired, qualified observations of the same fault."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evalium.behavior_overlap import compare_faults, write_behavior_overlap
from evalium.case import sha
from evalium.experiment import Experiment


class BehaviorOverlapTests(unittest.TestCase):
    def setUp(self):
        self.variants = [{"id": k, "sha256": "hash-" + k, "role": role} for k, role in (
            ("control", "accepted_control"), ("miss", "partial_fix"), ("edge", "partial_fix"))]
        self.panel = {"instance": "pr", "base_commit": "base", "patch_sha256": "patch", "variants": self.variants}
        self.scores = {}
        for selector, answers in (("first", ("accepted", "rejected")), ("second", ("accepted", "accepted"))):
            self.scores[selector] = self.make_score(*answers)
        self.evidence = {"image_id": "image", "developer_reference": {
            "image_id": "image", "developer_patch_sha256": "human"},
            "developer_scores": self.scores, "variants": [{**v, "developer": {
                "image_id": "image", "developer_patch_sha256": "human", "instance": "pr", "variant_sha256": v["sha256"]
            }} for v in self.variants]}
        self.agent = self.make_score("rejected", "accepted")

    @staticmethod
    def make_score(miss, edge):
        return {"accepts_controls": True, "reference_eligible": True,
                "variants": {"miss": {"outcome": miss}, "edge": {"outcome": edge}}}

    def compare(self):
        return [r["category"] for r in compare_faults(self.panel, self.evidence, self.agent, list(self.scores))]

    def test_suite_union_and_unknowns(self):
        self.assertEqual(self.compare(), ["generated_only", "developer_only"])
        self.scores["second"]["variants"] = {}
        self.assertEqual(self.compare(), ["unknown", "developer_only"])
        self.scores["first"] = self.make_score("rejected", "accepted")
        self.scores["second"] = self.make_score("accepted", "accepted")
        self.assertEqual(self.compare(), ["both", "neither"])
        self.scores["second"]["accepts_controls"] = False
        self.assertEqual(self.compare(), ["unknown", "unknown"])

    def test_missing_control_identity_and_unqualified_candidate(self):
        self.evidence["variants"][0]["developer"].pop("variant_sha256")
        self.assertEqual(self.compare(), ["unknown", "unknown"])
        self.evidence["variants"][0]["developer"]["variant_sha256"] = self.variants[0]["sha256"]
        self.agent["reference_eligible"] = False
        self.assertEqual(self.compare(), ["unknown", "unknown"])

    def test_empty_and_unassigned_panels(self):
        plan = Experiment(version=1, instances=["pr", "no-panel"], contrast="off",
                          models=[{"label": "m", "model": "model", "budget_usd": 1}])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "panel.json"
            path.write_text(json.dumps(self.panel))
            panels = {"pr": (path, sha(path.read_bytes()))}
            name = write_behavior_overlap(plan, panels, root, [])
            result = json.loads((root / name).read_text())
            self.assertEqual(result["instances_without_panel"], ["no-panel"])
            self.assertEqual(len(result["comparisons"]), 2)
            for row in result["comparisons"]:
                self.assertEqual(row["counts"]["unknown"], row["assigned_partial_fixes"])
                self.assertEqual(row["counts"]["unknown"], 2)
                self.assertIsNone(row["candidate_sha256"])
            dest = root / "panels" / "pr" / "discrimination.json"
            dest.parent.mkdir(parents=True)
            dest.write_text(json.dumps({"instance": "wrong", "panel_sha256": "elsewhere",
                                       "base_commit": "base", "production_patch_sha256": "patch"}))
            with self.assertRaisesRegex(ValueError, "revision or panel"):
                write_behavior_overlap(plan, panels, root, [])

    def test_incomplete_historical_calibration_and_reference_failure_keep_full_denominator(self):
        plan = Experiment(version=1, instances=["pr"], contrast="off",
                          models=[{"label": "m", "model": "model", "budget_usd": 1}])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "panel.json"
            path.write_text(json.dumps(self.panel))
            digest = sha(path.read_bytes())
            panels = {"pr": (path, digest)}
            dest = root / "panels" / "pr" / "discrimination.json"
            dest.parent.mkdir(parents=True)
            evidence = {"instance": "pr", "panel_sha256": digest, "base_commit": "base",
                        "production_patch_sha256": "patch", "candidates": [], "variants": [self.variants[0]]}
            for status in ("incomplete_panel", "reference_control_failed"):
                dest.write_text(json.dumps({**evidence, "status": status}))
                name = write_behavior_overlap(plan, panels, root, [])
                results = json.loads((root / name).read_text())["comparisons"]
                self.assertTrue(all(r["counts"]["unknown"] == 2 for r in results))
            evidence["developer_reference"] = {"instance": "pr", "developer_relevant_tests": ["one", "one"]}
            dest.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, "duplicate developer selectors"):
                write_behavior_overlap(plan, panels, root, [])
