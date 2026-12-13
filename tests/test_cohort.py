"""Exercise worker orchestration without Docker, PR source code or model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evalium.cohort import (
    cohort_directory,
    mark_generation_dispatch,
    recovery_record,
    retryable_before_generation,
    track_generation,
)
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

    def test_unpaid_generation_resume_archives_partial_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "result.json"
            record = {"instance": root.name, "phase": "paired_generation", "model_dispatch": "pending",
                      "status": "error", "finished": True}
            write_json(checkpoint, record)
            draft = root / "draft"
            draft.mkdir()
            (draft / "public-prompt.txt").write_text("draft has not dispatched")
            self.assertTrue(retryable_before_generation(record))
            self.assertIsNone(recovery_record(root, ["baseline", "guided"]))
            self.assertFalse(draft.exists())
            archived = root / "restarts" / "generation-1" / "draft" / "public-prompt.txt"
            self.assertEqual(archived.read_text(), "draft has not dispatched")
            self.assertEqual(json.loads((root / "restarts" / "checkpoint-1.json").read_text()), record)

    def test_dispatch_boundary_precedes_provider_and_excludes_local_budget_denials(self):
        from evalium.generation.model import BudgetedLLM, DispatchLimitError

        llm = BudgetedLLM(model="openai/gpt-4o-mini", api_key="fixture", evalium_input_cap=10)
        events = []
        with track_generation(lambda: events.append("checkpoint")):
            with patch("evalium.generation.model.token_counter", return_value=15):
                with self.assertRaises(DispatchLimitError):
                    llm._reserve([], None, None)
            self.assertEqual(events, [])
            llm._blocked_reason = None
            with patch("evalium.generation.model.token_counter", return_value=2):
                llm._reserve([], None, None)
                events.append("could send")
        mark_generation_dispatch()
        self.assertEqual(events, ["checkpoint", "could send"])

    def test_real_worker_checkpoint_survives_interruption_after_provider_boundary(self):
        from contextlib import nullcontext
        from evalium.verified import evaluate_instance

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = SimpleNamespace(provisioning={}, image="official",
                                      observe=lambda *args: {"status": "passed", "revision": "head"})
            args = SimpleNamespace(cache=root, pull=False, image_source="published", image_policy="pull",
                                   control=None, contrast=False, contrast_mode=None, base_examples=True,
                                   prompt_profile="testing")
            row = {"instance_id": root.name, "base_commit": "base", "patch": "patch"}

            def stop(*args, **kwargs):
                mark_generation_dispatch()
                raise KeyboardInterrupt

            with (patch("evalium.verified.prepare_verified",
                        return_value=nullcontext(("official", sandbox, [{"pytest": ["test"]}]))),
                  patch("evalium.benchmark.run_paired", side_effect=stop)):
                with self.assertRaises(KeyboardInterrupt):
                    evaluate_instance(args, row, root, object(), None)
            record = recovery_record(root, ["baseline", "guided"])
            self.assertEqual(record["model_dispatch"], "started")
            self.assertEqual(record["status"], "interrupted_generation")

    def test_retry_requires_checkpoint_and_disk_to_agree_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = {"instance": root.name, "phase": "prepare_environment", "status": "error", "finished": True}
            path = root / "result.json"
            write_json(path, record)
            self.assertIsNone(recovery_record(root, ["baseline", "guided"]))
            self.assertEqual(json.loads((root / "restarts/checkpoint-1.json").read_text()), record)
            (root / "draft").mkdir()
            with self.assertRaisesRegex(ValueError, "refusing automatic retry"):
                recovery_record(root, ["baseline", "guided"])
            write_json(path, {**record, "phase": "paired_generation"})
            self.assertEqual(recovery_record(root, ["baseline", "guided"])["status"], "error")

    def test_only_runner_failures_make_a_completed_control_or_preflight_retryable(self):
        for status in ("timeout", "assertion_failure"):
            for record in (
                {"phase": "preflight", "status": "preflight_failed",
                 "panel_attempts": [{"observations": [{"status": status}]}]},
                {"phase": "control", "status": "control_failed", "control": {
                    "p2p": {"with_candidate": {"status": status}},
                }},
            ):
                self.assertIs(retryable_before_generation(record), status == "timeout")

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
                manifest_path = output / "cohort.json"
                manifest = json.loads(manifest_path.read_text())
                write_json(manifest_path, {**manifest, "evidence_schema": manifest["evidence_schema"] - 1})
                with self.assertRaisesRegex(ValueError, "original cohort"):
                    verified(args, output)
                write_json(manifest_path, manifest)
                args.instances = ["b", "a"]
                with self.assertRaisesRegex(ValueError, "original cohort"):
                    verified(args, output)


def test_timeout_preserves_typed_cause_and_usage_gap_without_replaying(tmp_path):
    from contextlib import nullcontext
    from uuid import uuid4

    from openhands.sdk.conversation.exceptions import ConversationRunError
    from openhands.sdk.llm.exceptions.types import LLMTimeoutError

    from evalium.results import summarize
    from evalium.verified import evaluate_instance

    root = tmp_path / "pr"
    write_json(tmp_path / "cohort.json", {"instances": ["pr"], "arms": ["baseline", "guided"],
                                          "model": "m", "dataset_revision": DATASET_REVISION})
    sandbox = SimpleNamespace(provisioning={}, image="official",
                              observe=lambda side, *_: {"status": "passed", "revision": side})
    args = SimpleNamespace(cache=tmp_path, pull=False, image_source="published", image_policy="cached",
                           control=None, contrast=False, contrast_mode=None, base_examples=True, prompt_profile="testing")

    def timeout(*args, **kwargs):
        mark_generation_dispatch()
        (root / "draft").mkdir()
        write_json(root / "draft/usage.json", {"model": "m", "usage_complete": False, "dispatch_count": 9,
                   "request_timeout_seconds": 75, "sdk_turns": [{"last_conversation_error": {
                       "category": "provider_timeout", "code": "LLMTimeoutError", "reported_timeout_seconds": 75}}],
                   "calls": [{}] * 8, "reported_subtotal_usd_without_cache_discount": 0.02})
        raise ConversationRunError(uuid4(), LLMTimeoutError("private-provider-payload"))

    with (patch("evalium.verified.prepare_verified", return_value=nullcontext(("official", sandbox, [{}]))),
          patch("evalium.benchmark.run_paired", side_effect=timeout) as paired):
        record = evaluate_instance(args, {"instance_id": "pr", "base_commit": "base", "patch": "fix"},
                                   root, object(), None)
    paired.assert_called_once()
    assert not retryable_before_generation(record)
    assert "private-provider-payload" not in (root / "result.json").read_text()
    summary = summarize(tmp_path)
    row, = summary["instances"]
    assert row["error_type"] == "ConversationRunError"
    assert row["conversation_cause"] == "LLMTimeoutError"
    assert row["conversation_errors"] == record["conversation_errors"]
    assert row["conversation_errors"]["draft"]["reported_timeout_seconds"] == 75
    assert row["stage_usage"]["draft"]["dispatches_without_usage"] == 1
    assert ["pr", "draft"] in summary["missing_usage_records"]
    assert summary["known_estimated_usd"] == 0.02


def test_recovery_reports_stage_specific_timeout_without_copying_provider_payload(tmp_path):
    from evalium.generation.diagnostics import error_citation

    event = {"code": "LLMTimeoutError", "id": "8f013739-7248-46ab-82d8-100f4d6c14f8",
             "detail": "private request timed out after 75 seconds. key=private"}
    citation = error_citation(event)
    assert citation == {"code": "LLMTimeoutError", "event_id": event["id"],
                        "category": "provider_timeout", "reported_timeout_seconds": 75}
    write_json(tmp_path / "result.json", {"instance": tmp_path.name, "phase": "paired_generation",
                                         "model_dispatch": "started"})
    for stage in ("draft", "guided"):
        (tmp_path / stage).mkdir()
    (tmp_path / "draft/usage.json").write_text("{")
    write_json(tmp_path / "guided/usage.json", {
        "dispatch_count": 2, "usage_complete": False, "request_timeout_seconds": 180,
        "sdk_turns": [{}, {"last_conversation_error": {**citation, "detail": event["detail"]}}],
    })
    record = recovery_record(tmp_path, ["baseline", "guided"])
    assert record["status"] == "interrupted_generation"
    assert record["conversation_errors"] == {
        "draft": {"category": "unreadable_usage"},
        "guided": dict(citation, dispatches=2, usage_complete=False, request_timeout_seconds=180),
    }
    assert "private" not in (tmp_path / "result.json").read_text()
    assert "code" not in error_citation({"code": "unexpected secret", "id": "bad"})
