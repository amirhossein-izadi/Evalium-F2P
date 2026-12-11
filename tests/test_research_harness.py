"""Regression cases for blinded comparison and coverage-saturated refinement."""
import json
from pathlib import Path
import tempfile
import unittest

from evalium.agent import select_candidate
from evalium.contrast import changed_predicates, disagreement_examples
from evalium.discrimination.outcomes import outcome
from evalium.discrimination.scoring import compare_developer_variants, panel_metrics
from evalium.evaluation import reproduction_evidence
from evalium.results import compare_models, summarize
from evalium.study import stable_coverage


class ResearchHarnessTests(unittest.TestCase):
    def test_model_comparison_rejects_different_prompt_protocols(self):
        first = {"cohort": {"protocol_revision": 2, "instances": ["a"], "arms": ["baseline"]}}
        second = {"cohort": {**first["cohort"], "protocol_revision": 3}}
        with self.assertRaisesRegex(ValueError, "protocol revisions"):
            compare_models({"first": first, "second": second})

    def test_model_comparison_requires_equal_evidence_access(self):
        with self.assertRaisesRegex(ValueError, "base-example"):
            compare_models({"a": {"cohort": {"protocol_revision": 4, "base_examples": True}},
                            "b": {"cohort": {"protocol_revision": 4, "base_examples": False}}})

    def test_model_comparison_rejects_different_contrast_mode_and_settings(self):
        def study(**overrides):
            cohort = {"protocol_revision": 6, "instances": ["a"], "arms": ["baseline"],
                      "contrast_mode": "disagreement",
                      "model_settings": {"input_cap": 32768, "output_cap": 1800, "reasoning_effort": None}}
            cohort.update(overrides)
            return {"cohort": cohort,
                    "instances": [{"instance": "a", "image_id": "img",
                                   "arms": {"baseline": {"status": "evaluated", "candidate_passed": True,
                                                         "covered_fraction": None, "eligible": None}}}]}
        compare_models({"a": study(), "b": study()})
        with self.assertRaisesRegex(ValueError, "contrast modes"):
            compare_models({"a": study(), "b": study(contrast_mode="condition")})
        with self.assertRaisesRegex(ValueError, "reviewer budgets"):
            compare_models({"a": study(), "b": study(review_protocol={"stage_call_limit": 7})})
        with self.assertRaisesRegex(ValueError, "model settings"):
            compare_models({"a": study(), "b": study(model_settings={"input_cap": None})})

    def test_same_profile_name_is_insufficient_when_prompt_bytes_differ(self):
        def study(digest):
            return {"cohort": {"protocol_revision": 5, "prompts": {
                "profile": "core", "asset_sha256": {"messages.toml": digest}}}}
        with self.assertRaisesRegex(ValueError, "asset digests"):
            compare_models({"a": study("old"), "b": study("new")})

    def test_same_prompt_assets_are_insufficient_when_writer_tools_differ(self):
        from unittest.mock import patch

        from evalium.generation.prompts import prompt_manifest

        original = prompt_manifest("core")
        with patch("evalium.generation.prompts.rendering.writer_tool_digest", return_value="changed"):
            changed = prompt_manifest("core")
        self.assertEqual(original["asset_sha256"], changed["asset_sha256"])
        with self.assertRaisesRegex(ValueError, "asset digests"):
            compare_models({"a": {"cohort": {"prompts": original}},
                            "b": {"cohort": {"prompts": changed}}})

    def test_only_changed_predicates_are_disclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def f(v):\n    if v:\n        return [x for x in v if x is not None]\n")
            conditions = changed_predicates(root, {"app.py": [3]})
            self.assertEqual(conditions, [{"file": "app.py", "line": 3, "condition": "x is not None"}])
            examples, = disagreement_examples(conditions)
            self.assertEqual(examples["hypothetical_rival"], "bool(x)")
            self.assertIn({"value": "", "head_condition": True, "rival_condition": False}, examples["disagreements"])

    def test_threshold_rival_and_unsupported_comparison(self):
        values = disagreement_examples([{"condition": "count < 4"}, {"condition": "a in table"}])
        self.assertEqual(len(values), 1)
        self.assertEqual(values[0]["disagreements"], [{"value": 4, "head_condition": False, "rival_condition": True}])

    def test_fair_selection_when_coverage_is_saturated(self):
        observation = {"revision": "head", "status": "passed", "changed_lines": {"p.py": {"eligible": [2], "hit": [2]}}}
        first = {"behavioral_candidate": True, "observations": [observation], "id": 1}
        second = {**first, "id": 2}
        self.assertIs(select_candidate([first, second])[0], first)
        self.assertIs(select_candidate([first, second], prefer_revision_on_tie=True)[0], second)
        self.assertIs(select_candidate([first, {**second, "behavioral_candidate": False}],
                                       prefer_revision_on_tie=True)[0], first)

    def test_setup_errors_flakes_and_singletons_do_not_reject_a_variant(self):
        failure = {"status": "assertion_failure", "exception": "AssertionError", "test": "test_it",
                   "in_test_body": True, "detail": "AssertionError: x"}
        self.assertEqual(outcome([failure] * 3, "test_it"), "rejected")
        self.assertEqual(outcome([failure], "test_it"), "inconclusive")
        for other in [{"status": "load_error"}, {"status": "passed"}, {**failure, "in_test_body": False},
                      {**failure, "detail": "AssertionError: y"}]:
            self.assertEqual(outcome([failure, other], "test_it"), "inconclusive")

    def test_variant_must_execute_the_reference_selector_on_every_replay(self):
        passed = {"status": "passed", "test": "test_it"}
        self.assertEqual(outcome([passed, passed], "test_it"), "accepted")
        for alternate in [{"status": "passed"}, {**passed, "test": "test_something_else"}]:
            self.assertEqual(outcome([alternate, alternate], "test_it"), "inconclusive")
            self.assertEqual(outcome([passed, alternate], "test_it"), "inconclusive")
        self.assertEqual(outcome([passed, passed], None), "inconclusive")

    def test_panel_diagnostics_keep_uncalibrated_variants_in_bounds(self):
        variants = {"wrong_one": {"role": "partial_fix", "status": "calibrated"},
                    "wrong_two": {"role": "partial_fix", "status": "not_run"},
                    "correct": {"role": "accepted_control", "status": "calibrated"}}
        records = {"wrong_one": {"outcome": "rejected"}, "wrong_two": {"outcome": "rejected"},
                   "correct": {"outcome": "accepted"}}
        profile = panel_metrics(variants, records, True)["validation_profile"]
        self.assertEqual(profile["wrong_detection_bounds"], [0.5, 1.0])
        self.assertEqual(profile["correct_acceptance_bounds"], [1.0, 1.0])
        self.assertEqual(profile["balanced_accuracy_bounds"], [0.75, 1.0])
        self.assertEqual(profile["joint_validation_status"], "incomplete_panel")
        self.assertIsNone(profile["joint_validation"])
        variants["wrong_two"]["status"] = "calibrated"
        profile = panel_metrics(variants, records, True)["validation_profile"]
        self.assertEqual(profile["joint_validation_status"], "validated")
        self.assertIs(profile["joint_validation"], True)
        records["correct"]["outcome"] = "rejected"
        profile = panel_metrics(variants, records, True)["validation_profile"]
        self.assertEqual(profile["joint_validation_status"], "failed_panel")
        self.assertIs(profile["joint_validation"], False)

    def test_human_overlap_requires_joint_observations_and_eligible_references(self):
        names = ("both", "generated", "developer", "unknown", "control")
        variants = {name: {"status": "calibrated", "role": "accepted_control" if name == "control" else "partial_fix"}
                    for name in names}
        def record(values):
            return {"reference_eligible": True,
                    "variants": {name: {"outcome": val} for name, val in zip(names, values, strict=True)}}
        candidate = record(("rejected", "rejected", "accepted", "inconclusive", "accepted"))
        developer = record(("rejected", "accepted", "rejected", "rejected", "accepted"))
        compared = compare_developer_variants(variants, candidate, developer)
        self.assertEqual(compared["developer_partial_rejections_jointly_observed"], 2)
        self.assertEqual(compared["developer_rejection_recall_on_jointly_observed"], 0.5)
        self.assertEqual(compared["variant_ids_by_outcome"]["partial_fix"], {
            "both_rejected": ["both"], "generated_only_rejected": ["generated"],
            "developer_only_rejected": ["developer"], "unmeasured_or_inconclusive": ["unknown"],
        })
        self.assertEqual(compare_developer_variants(variants, candidate, {**developer, "reference_eligible": None}),
                         {"status": "unknown_reference"})

    def test_frozen_summary_backfills_reproduction_evidence_and_counts_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cohort.json").write_text(json.dumps({"instances": ["a", "b"], "arms": ["guided"],
                                                         "model": "m", "dataset_revision": "rev"}))
            guided = root / "a/guided"
            guided.mkdir(parents=True)
            runner = {"arm": "guided", "status": "evaluated", "raw_flip": True, "stable_flip": True,
                      "behavioral_candidate": False, "p2p": True}
            (guided.parent / "result.json").write_text(json.dumps({"instance": "a", "dataset_revision": "rev",
                "status": "ready", "phase": "complete", "runs": [runner]}))
            score = {**runner, "p2p": {"passed": True}, "failure_kind": "outside_test_body",
                     "observations": [{"revision": "base", "status": "load_error"},
                                      {"revision": "head", "status": "passed"}]}
            (guided / "report.json").write_text(json.dumps({"instance": "a", "generation": {"arm": "guided"},
                                                            "score": score}))
            (guided / "usage.json").write_text(json.dumps({"model": "m", "sdk_turns": [
                {"tool_actions": {"ReadSourceTool": 2}}, {"tool_actions": {"SubmitTestTool": 1}},
            ]}))
            summary = summarize(root)
            funnel = summary["reproduction_funnel"]["guided"]
            self.assertEqual((funnel["assigned"], funnel["stable_nonbehavioral_flips"]), (2, 1))
            self.assertEqual(funnel["stable_base_failure_kinds"], {"outside_test_body": 1})
            self.assertEqual(funnel["executability_unavailable"], 1)
            self.assertIsNone(funnel["conditional_f2p_and_p2p_rate"])
            self.assertEqual(summary["sdk_action_census"]["guided"], {
                "stages_with_action_telemetry": 1, "assigned": 2,
                "recorded_actions": {"ReadSourceTool": 2, "SubmitTestTool": 1},
            })

    def test_reverse_flip_requires_repeated_behavioral_failure_on_head(self):
        base = {"revision": "base", "status": "passed", "test": "test_it"}
        head = {"revision": "head", "status": "assertion_failure", "test": "test_it",
                "in_test_body": True, "exception": "AssertionError", "test_line": 9,
                "detail": "AssertionError: wrong value"}
        self.assertIs(reproduction_evidence({"observations": [base, head] * 2})["reverse_behavioral_flip"], True)
        self.assertIsNone(reproduction_evidence({"observations": [base, head]})["reverse_behavioral_flip"])
        broken = {**head, "status": "load_error"}
        self.assertIs(reproduction_evidence({"observations": [base, broken] * 2})["reverse_behavioral_flip"], False)

    def test_repeated_hits_intersect_and_failed_human_suite_has_no_coverage_score(self):
        def head(hits):
            return {"status": "passed", "changed_lines": {"p.py": {"eligible": [1, 2], "hit": hits}}}
        self.assertEqual(stable_coverage([head([1]), head([1, 2])])["p.py"]["hit"], [1])
        self.assertIsNone(stable_coverage([head([1]), {"status": "panel_failure"}]))

    def test_interrupted_cohort_keeps_denominator_and_unknown_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cohort.json").write_text(json.dumps({"instances": ["a", "b"], "arms": ["baseline", "guided"],
                                                        "model": "m", "dataset_revision": "rev"}))
            (root / "a").mkdir()
            (root / "a/result.json").write_text(json.dumps({"instance": "a", "dataset_revision": "rev",
                "status": "error", "phase": "paired_generation", "runs": []}))
            report = summarize(root)
            self.assertEqual(report["arms"]["guided"]["intended"], 2)
            self.assertEqual(report["infrastructure_counts"], {"error": 1, "not_started": 1})
            self.assertEqual(report["comparisons"][0]["pair_counts"], {"missing_or_unevaluated": 2})
            self.assertEqual(len(report["missing_usage_records"]), 3)

    def test_generic_exception_needs_a_product_frame_and_excludes_setup_failures(self):
        from evalium.sandbox import classify_base_failure

        ob = {"status": "error", "in_test_body": True, "exception": "UnicodeDecodeError",
              "production_frames": [{"path": "encoding.py", "line": 8, "function": "encode"}]}
        self.assertEqual(classify_base_failure(ob, object()), "product_exception")
        self.assertEqual(classify_base_failure({**ob, "production_frames": []}, object()), "unattributed_exception")
        self.assertEqual(classify_base_failure({**ob, "exception": "ModuleNotFoundError"}, object()), "setup_or_runtime_error")
        self.assertEqual(classify_base_failure({**ob, "in_test_body": False}, object()), "outside_test_body")

    def test_generic_official_freeze_uses_only_public_provenance(self):
        from unittest.mock import patch
        from evalium.case import sha
        from evalium.study import freeze, read_frozen
        from evalium.verified import DATASET_REVISION

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "arm"
            run.mkdir()
            source = b"candidate"
            (run / "selected.py").write_bytes(source)
            report = {"instance": "example__project-1", "base_commit": "base", "patch_sha256": sha(b"delta"),
                      "dataset_revision": DATASET_REVISION, "candidate_sha256": sha(source),
                      "generation": {"model": "m", "guided": True, "arm": "contrast"}}
            (run / "report.json").write_text(json.dumps(report))
            with patch("evalium.verified.load_public", return_value=[{"base_commit": "base", "patch": "delta"}]) as loader:
                freeze([run], root / "frozen", root / "cache")
            loader.assert_called_once_with(root / "cache", [report["instance"]])
            row, = read_frozen(root / "frozen")
            self.assertEqual(row["arm"], "contrast")
            altered = [{**row, "arm": "guided"}]
            (root / "frozen/freeze.json").write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "disagrees"):
                read_frozen(root / "frozen")


class CausalOutcomeTests(unittest.TestCase):
    def test_worker_structured_causality_survives_multiline_and_clipped_tracebacks(self):
        import unittest as unit
        from unittest.mock import Mock

        from evalium.discrimination.outcomes import variant_outcome
        from evalium.worker.candidate import run_suite

        product = {}
        exec(compile("def product():\n    raise ValueError('first line\\nsecond line')\n",
                     "/repo/production.py", "exec"), product)
        namespace = {"unittest": unit, "product": product["product"]}
        filename = "/candidate.py"
        exec(compile('''\
class Candidate(unittest.TestCase):
    def test_contract(self):
        product()

class Witness(unittest.TestCase):
    def test_contract(self):
        try:
            product()
        except ValueError as cause:
            raise AssertionError("explanation " * 400) from cause

class Suppressed(unittest.TestCase):
    def test_contract(self):
        try:
            product()
        except ValueError:
            raise AssertionError("explanation " * 400) from None
''', filename, "exec"), namespace)

        def observe(owner):
            test = namespace[owner]("test_contract")
            return run_suite(unit.TestSuite([test]), filename, Mock())

        failure, witness = observe("Candidate"), observe("Witness")
        self.assertEqual(len(witness["detail"]), 3500)
        self.assertNotIn("ValueError", witness["detail"])
        self.assertEqual(variant_outcome([failure] * 3, failure["test"], [witness] * 3), "rejected")
        self.assertIsNone(observe("Suppressed")["causal_product_exception"])
        self.assertEqual(variant_outcome([failure] * 3, failure["test"], [observe("Suppressed")] * 3),
                         "inconclusive")

        different_type = {**failure, "exception_type": "application.ValueError"}
        self.assertEqual(variant_outcome([failure, different_type], failure["test"], [witness] * 3), "inconclusive")
        self.assertEqual(variant_outcome([different_type] * 3, failure["test"], [witness] * 3), "inconclusive")

    def test_corroborated_product_error_and_ambiguous_failures(self):
        from evalium.discrimination.outcomes import variant_outcome

        trace = 'Traceback:\n  File "/repo/core.py", line 9, in render\nValueError: unexpected input'
        failure = {"status": "error", "exception": "ValueError", "detail": trace,
                   "production_frames": [{"path": "core.py", "line": 9, "function": "render"}],
                   "in_test_body": True, "test": "test_public"}
        wrapper = trace + "\n\nDuring handling of the above exception, another exception occurred:\n\nAssertionError: contract"
        witness = {**failure, "status": "assertion_failure", "exception": "AssertionError", "detail": wrapper}
        def evaluate(rows, reference):
            return variant_outcome(rows, "test_public", reference)
        self.assertEqual(evaluate([failure]*3, [witness]*3), "rejected")
        for wrong in ({**failure, "detail": trace.replace("line 9", "line 11")},
                      {**failure, "in_test_body": False}, {**failure, "test": "other"},
                      {**failure, "status": "setup_error"}, {**failure, "production_frames": []},
                      {**failure, "exception": "ImportError"}):
            self.assertEqual(evaluate([failure, wrong], [witness]*3), "inconclusive")
        self.assertEqual(evaluate([failure]*3, [{**witness, "detail": "AssertionError"}]*3), "inconclusive")

    def test_image_mode_only_gate(self):
        from evalium.verified import mode_only_changes
        delta = ":100644 100755 abc abc M\ta.py"
        self.assertTrue(mode_only_changes(delta))
        for other in ("", delta.replace("abc abc", "abc def"), delta.replace("100755", "120000")):
            self.assertFalse(mode_only_changes(other))

    def test_coverage_wheel_selected_by_python_version(self):
        from evalium.case import coverage_wheel_spec
        self.assertEqual(coverage_wheel_spec((3, 9))[0], "coverage-7.6.12.whl")
        self.assertEqual(coverage_wheel_spec((3, 8))[0], "coverage-7.4.4-cp38.whl")
        self.assertEqual(coverage_wheel_spec((3, 7))[0], "coverage-6.2-cp37.whl")
        self.assertEqual(coverage_wheel_spec((3, 6))[0], "coverage-6.2-cp36.whl")
        with self.assertRaisesRegex(ValueError, "No coverage wheel"):
            coverage_wheel_spec((3, 5))

    def test_rescore_rejects_foreign_candidate_on_same_arm(self):
        from evalium.discrimination import score_panel

        panel = {"instance": "first", "variants": [
            {"id": "partial", "role": "partial_fix"}, {"id": "equivalent", "role": "accepted_control"}],
                 "candidates": [{"instance": "second", "arm": "guided", "model": "same-writer"}]}
        with self.assertRaisesRegex(ValueError, "different instances"):
            score_panel(panel)
