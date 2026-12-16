"""Exercise the worker entry point with a synthetic PR and in-process adapters."""
import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evalium.case import sha
from evalium.experiment import load_experiment, run_experiment
from evalium.images import ImagePin
from evalium.results import write_json
from evalium.study import read_frozen

MANIFEST = """
version = 1
instances = ["sample__calc-1"]
contrast = "disagreement"
[[models]]
label = "first"
model = "fake-one"
budget_usd = 1
[[models]]
label = "second"
model = "fake-two"
budget_usd = 1
"""
SOURCE = b"def test_total(self):\n    self.assertEqual(total(), 7)\n"


class Adapter:
    image = "sha256:" + "a" * 64
    digest = "sha256:" + "b" * 64
    provisioning = {"source": "published", "action": "cache_hit", "manifest_digest": digest}

    def observe(self, revision, candidate, mode="candidate"):
        return {"revision": revision, "test": "test_total", "status": "passed",
                "panel": {"status": "passed"}, "changed_lines": {"calc.py": {"eligible": [2], "hit": [2]}}}

    def verify(self, candidate, repeats):
        assert candidate == SOURCE
        before = {"revision": "base", "test": "test_total", "status": "assertion_failure",
                  "test_line": 2, "in_test_body": True, "exception": "AssertionError"}
        after = self.observe("head", candidate)
        return {"raw_flip": True, "stable_flip": True, "behavioral_candidate": True,
                "observations": [before, after] * repeats}


class ExperimentTests(unittest.TestCase):
    def test_from_manifest_to_freeze_and_comparison_then_resume(self):
        events = []
        @contextmanager
        def prepare(cache, row, pull, *, source, policy, pinned):
            events.append(("environment", pinned))
            if len(events) == 3:
                raise ValueError("temporary mirror failure")
            yield "synthetic:latest", Adapter(), [{"target": "old_test"}]

        def agent(sandbox, provider, output, arms, contrast_mode, *, base_examples, prompt_profile, evidence_router,
                  preflight_head, draft_access_context, feedback_policy):
            self.assertEqual(preflight_head, sandbox.observe("head", b"", "panel"))
            self.assertTrue(base_examples)
            self.assertEqual(prompt_profile, "core")
            self.assertEqual(evidence_router, "decision-fixture")
            self.assertEqual(draft_access_context, "routes")
            self.assertEqual(feedback_policy, "structured")
            events.append(("generation", provider.model))
            usage = {"model": provider.model, "calls": [], "estimated_cost_usd_without_cache_discount": 0}
            (output / "draft").mkdir()
            write_json(output / "draft/usage.json", usage)
            histories = {}
            for arm in arms:
                dest = output / arm
                dest.mkdir()
                (dest / "candidate-1.py").write_bytes(SOURCE)
                write_json(dest / "usage.json", usage)
                write_json(dest / "protocol.json", {"uncovered_changed_lines_shown": []})
                histories[arm] = [{**sandbox.verify(SOURCE, 2), "behavior": "total is seven", "artifact": "candidate-1.py",
                                   "sha256": sha(SOURCE)}]
            return histories

        def original_tests(frozen, dataset, dest, cache, image, official, *, jobs):
            self.assertEqual(jobs, 1)
            entries = read_frozen(frozen)
            expected = {"fake-one"} if frozen.parent.parent.name == "partial" else {"fake-one", "fake-two"}
            self.assertEqual({e["model"] for e in entries}, expected)
            self.assertEqual(len(entries), 3 * len(expected))
            self.assertTrue(official)
            events.append(("originals", len(entries)))
            dest.mkdir()
            write_json(dest / "comparison.json", [{"instance": "sample__calc-1", "status": "evaluated"}])

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            config = root / "experiment.toml"
            config.write_text('base_examples = true\ndraft_access_context = "routes"\nfeedback_policy = "structured"\n'
                              'prompt_profile = "core"\nevidence_router = "decision-fixture"\n' + MANIFEST)
            out = root / "results"
            stack.enter_context(patch("evalium.verified.load_public", return_value=[
                {"instance_id": "sample__calc-1", "base_commit": "base", "patch": "delta", "problem_statement": "Return the documented total."}]))
            stack.enter_context(patch("evalium.verified.prepare_verified", prepare))
            stack.enter_context(patch("evalium.provider.Provider.load", side_effect=lambda model, _: SimpleNamespace(
                model=model, runtime_settings=lambda: {"input_cap": None, "output_cap": None, "reasoning_effort": None},
                reserved_cost_usd=lambda arms: arms * 0.1)))
            stack.enter_context(patch("evalium.agent.generate_pair", agent))
            stack.enter_context(patch("evalium.experiment.runner.compare_developer", original_tests))
            self.assertEqual(run_experiment(config, out, root / "cache", None, False), 1)
            pin = ImagePin(Adapter.image, Adapter.digest)
            self.assertEqual(events, [("environment", None), ("generation", "fake-one"),
                                     ("environment", pin), ("originals", 3)])
            self.assertFalse((out / "frozen").exists())
            partial = json.loads((out / "results.json").read_text())
            self.assertEqual(partial["stage"], "awaiting_pre_generation_retry")
            self.assertEqual(partial["pre_generation_retries_pending"], [{"model": "second", "instance": "sample__calc-1"}])
            provisional = partial["partial_evaluation"]
            self.assertEqual(provisional["status"], "provisional")
            self.assertEqual(provisional["assigned_prs"], 1)
            self.assertEqual(len(read_frozen((out / provisional["freeze"]).parent)), 3)
            self.assertTrue((out / provisional["developer_comparison"]).is_file())
            self.assertEqual(json.loads((out / "images.json").read_text()), {
                "sample__calc-1": {"image_id": pin.image_id, "manifest_digest": pin.manifest_digest},
            })
            self.assertEqual(run_experiment(config, out, root / "cache", None, True), 1)
            self.assertEqual(events, [("environment", None), ("generation", "fake-one"), ("environment", pin),
                                     ("originals", 3), ("environment", pin), ("generation", "fake-two"), ("originals", 6)])
            archived = out / "models/second/sample__calc-1/restarts/checkpoint-1.json"
            self.assertEqual(json.loads(archived.read_text())["detail"], "temporary mirror failure")
            for entry in read_frozen(out / "frozen"):
                saved = json.loads((out / "frozen" / entry["report"]).read_text())
                self.assertEqual(saved["image_manifest_digest"], Adapter.digest)
            self.assertEqual(run_experiment(config, out, root / "cache", None, True), 1)
            self.assertEqual(len(events), 7)
            from evalium.observability.journal import status
            snapshot = status(out, timeline=True)
            self.assertEqual(snapshot["attempts"], 3)
            self.assertEqual(snapshot["operations"]["candidate.score"], 6)
            self.assertEqual(snapshot["operations"]["artifact.frozen"], 2)
            self.assertTrue(all(r["worker_sha256"] for r in snapshot["timeline"] if r["operation"] == "experiment"))
            self.assertEqual(snapshot["open_spans"], [])
            report = json.loads((out / "results.json").read_text())
            self.assertEqual(report["machine_stage"], "complete_with_gaps")
            # The stub writer emits no SDK trajectory.
            self.assertEqual(report["leakage_audit"]["status"], "insufficient_evidence")
            self.assertEqual(report["stage"], "awaiting_review")
            self.assertEqual(len(report["paired_model_comparisons"]), 3)
            self.assertEqual(report["paired_model_comparisons"][0]["counts"], {"both": 1})
            self.assertEqual(report["models"]["first"]["arms"]["contrast"]["candidate_and_p2p"], 1)
            self.assertEqual(report["models"]["first"]["cohort"]["draft_access_context"], "routes")
            self.assertEqual(report["models"]["first"]["cohort"]["feedback_policy"], "structured")
            self.assertEqual(report["models"]["first"]["reproduction_funnel"]["contrast"]["conditional_f2p_and_p2p_rate"], 1)
            with patch("evalium.generation.prompts.rendering.writer_tool_digest", return_value="changed"):
                with self.assertRaisesRegex(ValueError, "differs"):
                    run_experiment(config, out, root / "cache", None, True)
            config.write_text(config.read_text().replace('draft_access_context = "routes"', 'draft_access_context = "observables"'))
            with self.assertRaisesRegex(ValueError, "differs"):
                run_experiment(config, out, root / "cache", None, True)

    def test_validation_catches_duplicate_model_before_any_external_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "job.toml"
            path.write_text(MANIFEST.replace("fake-two", "fake-one"))
            with self.assertRaisesRegex(ValueError, "unique"):
                load_experiment(path)


def test_fixed_joint_profile_pins_the_expanded_configuration(tmp_path):
    from evalium.benchmark import generation_arms
    from evalium.experiment.manifest import Experiment

    path = tmp_path / "experiment.toml"
    path.write_text(MANIFEST.replace('contrast = "disagreement"', 'writer_profile = "fixed-joint-v1"'))
    plan, _, frozen = load_experiment(path)
    assert plan.calls_per_stage == 3 and plan.feedback_policy == "structured"
    assert plan.draft_access_context == "grounded_v3"
    assert plan.refinement_protocol == "matched" and plan.contrast == "off"
    assert not plan.judge
    assert generation_arms(refinement_protocol=plan.refinement_protocol,
                           writer_interventions=plan.writer_interventions) == ["baseline", "guided"]
    assert "joint_repair" in plan.writer_interventions
    assert not {"adaptive_joint_repair", "branch_repair", "focused_refinement"} & set(plan.writer_interventions)
    assert frozen["writer_interventions"] == plan.writer_interventions
    assert "joint_repair.toml" in frozen["prompts"]["asset_sha256"]
    assert Experiment.model_validate(plan.model_dump()) == plan
    path.write_text("calls_per_stage = 7\n" + path.read_text())
    assert load_experiment(path)[0].calls_per_stage == 7
    path.write_text(MANIFEST)
    legacy, _, legacy_manifest = load_experiment(path)
    assert not legacy.writer_interventions and "writer_interventions" not in legacy_manifest


def test_fixed_joint_profile_rejects_conflicting_or_unknown_options(tmp_path):
    import pytest

    path = tmp_path / "experiment.toml"
    for header in ('writer_profile = "other"', 'writer_profile = "fixed-joint-v1"',
                   'writer_profile = "fixed-joint-v1"\nwriter_interventions = []'):
        path.write_text(header + "\n" + MANIFEST)
        with pytest.raises(ValueError, match="writer_profile"):
            load_experiment(path)
