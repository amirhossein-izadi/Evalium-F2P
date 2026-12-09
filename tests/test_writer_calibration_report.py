"""Calibrations keep failed submissions, missing accounting, and unpaired environments visible."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evalium.case import sha
from evalium.experiment import load_experiment


PLAN_DIR = Path(__file__).resolve().parents[1] / "experiments/writer-calibration"
spec = importlib.util.spec_from_file_location("writer_calibration_report", PLAN_DIR / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class CalibrationReportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def record(self, condition="django-off", thinking="disabled", cap=1800):
        plan_path = PLAN_DIR / f"{condition}.toml"
        plan, _, manifest = load_experiment(plan_path)
        model, = plan.models
        instance, = plan.instances
        arms = ["baseline", "guided"] + (["judge"] if plan.judge else [])
        store = self.root / "models/deepseek"
        case = store / instance
        put(self.root / "experiment.json", manifest)
        put(store / "cohort.json", {"protocol_revision": manifest["protocol_revision"],
            "refinement_protocol": plan.refinement_protocol, "budget_usd": model.budget_usd,
            "model": model.model, "instances": [instance], "arms": arms,
            "model_settings": {"writer_thinking": thinking, "output_cap": cap, "input_cap": 32768}})
        put(case / "result.json", {"instance": instance, "finished": True, "base_commit": "base",
            "patch_sha256": "patch", "image_id": "image",
            "runs": [{"arm": a, "status": "no_shared_draft"} for a in arms]})
        put(self.root / "results.json", {"stage": "no_candidates"})
        ledger = {"model": model.model, "writer_thinking": thinking, "output_token_limit_per_call": cap,
                  "dispatch_count": 1, "usage_complete": True, "chat_dispatches": [{"returned_tools": ["submit_test"]}],
                  "estimated_cost_usd_without_cache_discount": 0.013}
        put(case / "draft/usage.json", ledger)
        return plan_path, case, ledger

    def test_missing_and_failed_delivery_are_distinct_and_settings_are_checked(self):
        path = PLAN_DIR / "django-off.toml"
        row = report.summarize(self.root, path, "disabled", 1800)
        self.assertEqual(row["status"], "unobserved")
        self.assertIsNone(row["estimated_usd"])

        path, case, ledger = self.record()
        row = report.summarize(self.root, path, "disabled", 1800)
        self.assertIs(row["initial"]["submitted"], False)  # attempted tool call was never accepted
        self.assertEqual(row["initial"]["first_submit_request_dispatch"], 1)
        self.assertEqual(row["estimated_usd"], .013)

        put(case / "draft/usage.json", {**ledger, "estimated_cost_usd_without_cache_discount": None})
        self.assertIsNone(report.summarize(self.root, path, "disabled", 1800)["estimated_usd"])
        with self.assertRaisesRegex(ValueError, "effective settings"):
            report.summarize(self.root, path, "default", 1800)

    def test_sympy_repair_anchor_and_probe_attribution(self):
        path, case, ledger = self.record("sympy")
        result = json.loads((case / "result.json").read_bytes())
        for arm in result["runs"]:
            arm["status"] = "evaluated"
        put(case / "result.json", result)
        put(case / "draft/screening.json", [{"sha256": "original", "behavioral_candidate": False}])
        repair = {"initial_sha256": "original", "anchor_sha256": "repaired", "status": "repaired", "draft_dispatches": 1}
        repair_file = case / "draft/shared-repair.json"
        put(repair_file, repair)
        protocol = {"draft_sha256": "repaired", "shared_repair_sha256": sha(repair_file.read_bytes())}
        for arm in ("baseline", "guided", "judge"):
            put(case / arm / "protocol.json", protocol)
            put(case / arm / "usage.json", ledger)
        put(case / "judge/behavior-review.json", {"status": "no_applicable_edit", "dispatches": 0})
        row = report.summarize(self.root, path, "disabled", 1800)
        self.assertFalse(row["initial"]["first_screened_behavioral"])
        self.assertEqual(row["shared_repair"]["status"], "repaired")
        self.assertEqual(row["probe"]["reviewer_dispatches"], 0)
        self.assertIsNone(row["held_out"])
        put(case / "guided/protocol.json", {**protocol, "draft_sha256": "unrelated"})
        with self.assertRaisesRegex(ValueError, "fork disagrees"):
            report.summarize(self.root, path, "disabled", 1800)

    def test_delivery_configuration_requires_same_environment(self):
        env = {"base_commit": "base", "patch_sha256": "patch", "image_id": "image"}
        a = {"environment": env, "initial": {"submitted": True}}
        self.assertEqual(report.compare_writer_settings(a, {})["status"], "missing_environment")
        other = {**a, "environment": {**env, "image_id": "other"}}
        self.assertEqual(report.compare_writer_settings(a, other)["status"], "different_environment")
        self.assertTrue(report.compare_writer_settings(a, a)["django_off_submitted"])
