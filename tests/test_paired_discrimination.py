import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evalium.case import sha
from evalium.paired_discrimination import compare_experiment, compare_panel, summarize


def repetitions(verdict):
    observation = {"test": "selected", "status": "passed" if verdict == "accepted" else "assertion_failure",
                   "exception": None if verdict == "accepted" else "AssertionError", "in_test_body": True,
                   "detail": "AssertionError"}
    return [dict(observation) for _ in range(3)]


def artifacts():
    variants = [{"id": name, "role": role, "sha256": name + "-sha"}
                for name, role in (("control", "accepted_control"), ("first", "partial_fix"), ("second", "partial_fix"))]
    panel = {"instance": "one", "variants": variants, "base_commit": "base", "patch_sha256": "patch"}
    rows = []
    for arm, outcomes in (("judge", ["accepted", "rejected", "rejected"]), ("guided", ["accepted", "accepted", "rejected"])):
        rows.append({"instance": "one", "arm": arm, "model": "m",
                     "reference": {"behavioral_candidate": True, "p2p": {"passed": True}, "observations": repetitions("accepted")},
                     "variants": {v["id"]: {"outcome": o, "observations": repetitions(o)} for v, o in zip(variants, outcomes)}})
    evidence = {"instance": "one", "base_commit": "base", "production_patch_sha256": "patch",
                "witness_reference": {"behavioral_candidate": True, "p2p": {"passed": True}, "observations": repetitions("accepted")},
                "variants": [{**v, "status": "calibrated", "preexisting_panel": {"status": "passed"},
                              "witness": repetitions("accepted" if v["role"] == "accepted_control" else "rejected")}
                             for v in variants], "candidates": rows}
    return panel, evidence


class MatchedComparisonTests(unittest.TestCase):
    def test_contrast_and_unequal_pr_weights(self):
        panel, evidence = artifacts()
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["delta_fraction_bounds"], [0.5, 0.5])
        self.assertEqual(result["variant_pairs"]["judge_only"], 1)
        self.assertEqual(result["variant_pairs"]["both"], 1)
        second = {**result, "instance": "two", "delta_kill_count_bounds": [-1, -1], "assigned_partial_fixes": 1, "direction": "guided"}
        self.assertEqual(summarize([result, second])["macro_delta_fraction_bounds"], [-0.25, -0.25])

    def test_bad_control_never_wins(self):
        panel, evidence = artifacts()
        evidence["candidates"][0]["variants"]["control"]["observations"] = repetitions("rejected")
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["arms"]["judge"]["status"], "rejected_control")
        self.assertEqual(result["delta_kill_count_bounds"], [-1, 1])
        self.assertEqual(result["direction"], "uncertain")

    def test_missing_reference_and_explicit_failure_get_distinct_statuses(self):
        panel, evidence = artifacts()
        judge, guided = evidence["candidates"]
        del judge["reference"]["p2p"]
        guided["reference"]["p2p"]["passed"] = False
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["arms"]["judge"]["status"], "unknown_reference")
        self.assertEqual(result["arms"]["guided"]["status"], "failed_reference")
        self.assertEqual(result["delta_kill_count_bounds"], [-2, 2])

    def test_missing_arm_or_panel_and_calibration_failure(self):
        panel, evidence = artifacts()
        removed = evidence["candidates"].pop()
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["arms"]["guided"]["status"], "missing_candidate")
        self.assertEqual(result["delta_kill_count_bounds"], [0, 2])
        self.assertEqual(compare_panel(panel, None, "m")["delta_kill_count_bounds"], [-2, 2])
        evidence["candidates"].append(removed)
        evidence["variants"][1]["status"] = "calibration_failed"
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["variant_pairs"]["unknown"], 1)
        self.assertEqual(result["delta_kill_count_bounds"], [-1, 1])

    def test_mixing_provenance_or_duplicates_is_an_error(self):
        panel, evidence = artifacts()
        for key in ("instance", "production_patch_sha256", "base_commit"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_panel(panel, {**evidence, key: "other"}, "m")
        duplicate = copy.deepcopy(evidence)
        duplicate["candidates"].append(duplicate["candidates"][0])
        with self.assertRaises(ValueError):
            compare_panel(panel, duplicate, "m")
        evidence["variants"][1]["sha256"] = "another patch"
        with self.assertRaises(ValueError):
            compare_panel(panel, evidence, "m")

    def test_full_artifact_reader_preserves_missing_pr_and_rejects_draft_mismatch(self):
        from evalium.experiment import load_experiment

        def write_json(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(value).encode()
            path.write_bytes(data)
            return sha(data)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel, report = artifacts()
            plan = root / "plan.toml"
            plan.write_text('version=1\ninstances=["one","two"]\njudge=true\npanels=["one.json","two.json"]'
                            '\n[[models]]\nlabel="m"\nmodel="m"\nbudget_usd=1.0\n')
            report["panel_sha256"] = write_json(root / "one.json", panel)
            write_json(root / "two.json", {**panel, "instance": "two"})
            write_json(root / "experiment.json", load_experiment(plan)[2])
            model_dir = root / "models" / "m"
            write_json(model_dir / "cohort.json", {"model": "m", "instances": ["one", "two"], "arms": ["guided", "judge"],
                       "review_protocol": {"draft_call_limit": 6, "stage_call_limit": 6, "reviewer_shares_writer_budget": True}})
            stages = {s: {"dispatch_count": 1, "usage_complete": True} for s in ("guided", "judge", "draft")}
            summaries = [{"instance": i, "stage_usage": stages if i == "one" else {},
                          "arms": {s: {"covered_fraction": 0.75 if i == "one" else None} for s in ("judge", "guided")}}
                         for i in ("one", "two")]
            write_json(model_dir / "summary.json", {"instances": summaries})
            frozen = root / "frozen"
            frozen.mkdir()
            report["image_id"] = "image"
            stored = []
            freeze = []
            for row in report["candidates"]:
                arm = row["arm"]
                candidate = arm + ".py"
                source = b"code"
                (frozen / candidate).write_bytes(source)
                generation = {"model": "m", "arm": arm, "guided": True, "protocol": {"draft_sha256": "draft"}}
                artifact = {"instance": "one", "candidate_sha256": sha(source), "generation": generation, "image_id": "image"}
                name = arm + ".json"
                digest = write_json(frozen / name, artifact)
                entry = {"instance": "one", "model": "m", "arm": arm, "guided": True, "candidate": candidate,
                         "candidate_sha256": sha(source), "report": name, "report_sha256": digest}
                row.update(entry)
                freeze.append(entry)
                stored.append(artifact)
            write_json(frozen / "freeze.json", freeze)
            dest = root / "panels" / "one" / "discrimination.json"
            write_json(dest, report)
            result = compare_experiment(root, plan, "m")
            self.assertEqual(result["assigned_prs"], 2)
            self.assertFalse(result["all_stage_usage_complete"])
            self.assertEqual(result["macro_delta_fraction_bounds"], [-0.25, 0.75])
            stored[0]["generation"]["protocol"]["draft_sha256"] = "wrong draft"
            digest = write_json(frozen / freeze[0]["report"], stored[0])
            report["candidates"][0]["report_sha256"] = freeze[0]["report_sha256"] = digest
            write_json(frozen / "freeze.json", freeze)
            write_json(dest, report)
            with self.assertRaisesRegex(ValueError, "different drafts"):
                compare_experiment(root, plan, "m")

    def test_all_repetitions_must_be_attributable_to_the_test_body(self):
        panel, evidence = artifacts()
        first = evidence["candidates"][0]["variants"]["first"]
        first["observations"].pop()
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["variant_pairs"]["unknown"], 1)
        first["observations"] = [{"test": "selected", "status": "error", "exception": "ImportError",
                                  "in_test_body": False, "detail": "missing dependency"}] * 3
        result = compare_panel(panel, evidence, "m")
        self.assertEqual(result["variant_pairs"]["unknown"], 1)
        self.assertEqual(result["variant_pairs"]["judge_only"], 0)
