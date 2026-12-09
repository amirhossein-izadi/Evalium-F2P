"""Exercise worker orchestration without Docker, PR source code or model calls."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evalium.cohort import cohort_directory, recovery_record
from evalium.results import write_json
from evalium.verified import DATASET_REVISION, verified


class CohortTests(unittest.TestCase):
    def test_second_worker_cannot_claim_live_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "job"
            with cohort_directory(root, False):
                write_json(root / "cohort.json", {})
                with self.assertRaisesRegex(ValueError, "already owns"):
                    with cohort_directory(root, True):
                        self.fail("duplicate worker")

    def test_paid_interruption_is_never_relaunched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "result.json", {"instance": root.name, "phase": "paired_generation"})
            record = recovery_record(root, ["baseline", "guided"])
            self.assertEqual(record["status"], "interrupted_generation")
            self.assertEqual(recovery_record(root, ["baseline", "guided"]), record)

    def test_completed_pair_after_interruption_is_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "result.json", {"instance": root.name, "phase": "paired_generation"})
            write_json(root / "pair.json", {"instance": root.name, "runs": [
                {"arm": "baseline", "behavioral_candidate": True, "p2p": True},
                {"arm": "guided", "status": "no_shared_draft"}]})
            result = recovery_record(root, ["baseline", "guided"])
            self.assertEqual(result["solved_by_arm"], {"baseline": True, "guided": False})

    def test_resume_replays_only_unfinished_unpaid_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(cache=root, instances=["a", "b"], control=None, contrast=False,
                                   budget_usd=None, generate=False, resume=False)
            rows = [{"instance_id": i} for i in args.instances]
            started = []
            def fake_worker(args, row, case_dir, provider, control):
                case_dir.mkdir(exist_ok=True)
                name = row["instance_id"]
                started.append(name)
                record = {"instance": name, "phase": "preflight", "status": "running",
                          "dataset_revision": DATASET_REVISION, "runs": []}
                write_json(case_dir / "result.json", record)
                if name == "b" and not args.resume:
                    raise KeyboardInterrupt
                record.update(phase="complete", status="ready", finished=True)
                write_json(case_dir / "result.json", record)
                return record

            with patch("evalium.verified.load_public", return_value=rows), patch("evalium.verified.evaluate_instance", fake_worker):
                output = root / "job"
                with self.assertRaises(KeyboardInterrupt):
                    verified(args, output)
                args.resume = True
                self.assertEqual(verified(args, output), 0)
                self.assertEqual(verified(args, output), 0)
                self.assertEqual(started, ["a", "b", "b"])
                self.assertEqual(json.loads((output / "summary.json").read_text())["intended_instances"], 2)
                self.assertTrue((output / "b/restarts/checkpoint-1.json").is_file())
                args.instances = ["b", "a"]
                with self.assertRaisesRegex(ValueError, "original cohort"):
                    verified(args, output)
