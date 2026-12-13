"""Identical public behaviors must earn identical discrimination scores for both test origins."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evalium.developer_selectors import selector_observations
from evalium.discrimination import score_panel
from evalium.sandbox import reference_verdict


class SharedScoringTests(unittest.TestCase):
    test_id = "test_public"
    product = {"path": "core.py", "line": 8, "function": "solve"}
    trace = 'Traceback (most recent call last):\n  File "/repo/core.py", line 8, in solve\nValueError: wrong'

    def setUp(self):
        self.failure = {"exception": "ValueError", "in_test_body": True, "detail": self.trace,
                        "production_frames": [self.product]}
        self.witness = {"test": "witness", "exception": "AssertionError", "in_test_body": True, "status": "assertion_failure",
                        "detail": self.trace + "\nDuring handling of the above exception, another exception occurred:"
                                               "\nTraceback (most recent call last):\nAssertionError: expected value"}
        self.eligible = {"behavioral_candidate": True, "p2p": {"passed": True}}
        self.pass_record = {"test": self.test_id, "status": "passed"}
        self.fail_record = {**self.failure, "test": self.test_id, "status": "error"}

    def native(self, status, failure=None):
        return {"calls": {self.test_id: status}, "call_failures": {self.test_id: failure or {}},
                "exit_code": int(status == "failed")}

    def panel(self):
        return {"instance": "r-1", "witness_reference": {**self.eligible, "observations": [{"test": "witness"}]},
                "developer_reference": {
            "instance": "r-1", "developer_relevant_tests": [self.test_id],
            "reference_by_selector": {self.test_id: self.eligible}, "p2p": {"passed": True}},
            "variants": [
                {"id": "partial", "role": "partial_fix", "status": "calibrated", "witness": [self.witness]*3,
                 "preexisting_panel": {"status": "passed"},
                 "developer": {"status": "measured", "observations": [self.native("failed", self.failure)]*3}},
                {"id": "equiv", "role": "accepted_control", "status": "calibrated",
                 "preexisting_panel": {"status": "passed"}, "witness": [{"test": "witness", "status": "passed"}]*3,
                 "developer": {"status": "measured", "observations": [self.native("passed")]*3}}],
            "candidates": [{"instance": "r-1", "reference": {**self.eligible, "observations": [self.pass_record]},
                            "variants": {"partial": {"observations": [self.fail_record]*3},
                                         "equiv": {"observations": [self.pass_record]*3}}}]}

    def test_confirmation_regrade_rejects_missing_disagreeing_and_mixed_evidence(self):
        report = self.panel()
        report["confirmation_sha256"] = "a" * 64
        report["confirmation_reference"] = {**self.eligible, "observations": [{"test": "other"}]}
        for row in report["variants"]:
            row["confirmation"] = [dict(ob, test="other") for ob in row["witness"]]
        self.assertEqual(score_panel(report)["status"], "complete")
        for extra in ([], [self.witness] * 3, [{"test": "other", "status": "passed"}] * 3):
            damaged = deepcopy(report)
            damaged["variants"][0]["confirmation"] = extra
            self.assertEqual(score_panel(damaged)["status"], "incomplete_panel")
        del report["confirmation_sha256"], report["confirmation_reference"]
        for row in report["variants"]:
            del row["confirmation"]
        self.assertEqual(score_panel(report)["status"], "incomplete_panel")

    def test_multiline_assertion_diffs_keep_the_whole_message(self):
        from evalium.discrimination.outcomes import outcome
        event = {"test": self.test_id, "exception": "AssertionError", "in_test_body": True,
                 "status": "assertion_failure", "detail": "AssertionError: A != B\n- A\n+ B\n? ^\n\n"}
        self.assertEqual(outcome([event]*3, self.test_id), "rejected")
        changed = {**event, "detail": event["detail"].replace("A != B", "A != C")}
        self.assertEqual(outcome([event, changed, event], self.test_id), "inconclusive")

    def test_missing_legacy_fingerprint_cannot_establish_a_stable_flip(self):
        from evalium.discrimination.outcomes import outcome
        from evalium.failure_paths import failure_fingerprint

        base = {"revision": "base", "test": self.test_id, "exception": "AssertionError",
                "status": "assertion_failure", "in_test_body": True, "detail": " \n"}
        head = {"revision": "head", "test": self.test_id, "status": "passed"}
        score = reference_verdict([base, head] * 2, None)
        self.assertTrue(score["raw_flip"])
        self.assertFalse(score["stable_flip"])
        self.assertFalse(score["behavioral_candidate"])
        self.assertEqual(outcome([base] * 2, self.test_id), "inconclusive")
        modern = {**base, "failure_fingerprint": failure_fingerprint("")}
        self.assertTrue(reference_verdict([modern, head] * 2, None)["behavioral_candidate"])
        self.assertEqual(outcome([modern] * 2, self.test_id), "rejected")
        for field in ("failure_fingerprint", "subtest_failure_digest"):
            malformed = {**modern, field: ["invalid digest"]}
            self.assertFalse(reference_verdict([malformed, head] * 2, None)["behavioral_candidate"])
            self.assertEqual(outcome([malformed] * 2, self.test_id), "inconclusive")

    def test_same_assertion_site_with_different_messages_is_explained_but_still_unstable(self):
        base = {"revision": "base", "test": self.test_id, "exception": "AssertionError",
                "status": "assertion_failure", "in_test_body": True, "test_line": 42,
                "failure_fingerprint": "a" * 64}
        head = {"revision": "head", "test": self.test_id, "status": "passed"}
        events = [base, head, {**base, "failure_fingerprint": "b" * 64}, head, base, head]
        verdict = reference_verdict(events, None)
        self.assertTrue(verdict["raw_flip"])
        self.assertFalse(verdict["stable_flip"])
        self.assertFalse(verdict["behavioral_candidate"])
        self.assertEqual(verdict["instability_reason"], "failure_message_identity_changed")
        self.assertNotIn("instability_reason", reference_verdict([base, head] * 3, None))

    def test_developer_comparison_separates_skips_from_missing_and_failed(self):
        from evalium.case import Case
        from evalium.study import compare_instance

        selectors = ["test_sample.py::test_" + name for name in ("skip", "subtest", "failed", "missing")]
        skipped, partial, failed, missing = selectors
        developer_patch = (
            "diff --git a/test_sample.py b/test_sample.py\n"
            "new file mode 100644\n--- /dev/null\n+++ b/test_sample.py\n@@ -0,0 +1 @@\n+# test sample\n"
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, head = root / "base", root / "head"
            base.mkdir()
            head.mkdir()
            case = Case(SimpleNamespace(instance_id="fixture"), base, head, root, "")
            sandbox = SimpleNamespace(case=case, image="fixture", platform=None, python="python", changed={})
            original = {"instance_id": "fixture", "test_patch": developer_patch,
                        "FAIL_TO_PASS": json.dumps(selectors)}
            native = {"pytest": selectors, "options": []}
            for status, gaps in (("skipped", []), ("unmeasured", [missing])):
                with self.subTest(status=status):
                    def observe(revision, candidate, mode):
                        return {"revision": revision, "exit_code": 1, "status": "panel_failure",
                                "calls": {skipped: "skipped", partial: "failed",
                                          failed: "failed", missing: status},
                                "call_failures": {failed: {"exception": "AssertionError", "in_test_body": True,
                                                           "detail": "AssertionError: unrecovered"}},
                                "skipped_subtests": {partial: 1}}

                    with patch("evalium.study.Sandbox", return_value=SimpleNamespace(observe=observe)):
                        comparison = compare_instance(root, [], original, sandbox, native)
                    self.assertEqual(comparison["status"],
                                     "incomplete_developer_observations" if gaps else "evaluated")
                    self.assertIsNone(comparison["p2p"]["passed"])
                    self.assertEqual(comparison["p2p"]["status"], "not_run_no_eligible_selector")
                    self.assertEqual(comparison["developer_observation_gaps"], {"base": gaps, "head": gaps})
                    expected_skips = {"whole_test": sorted([skipped] if gaps else [skipped, missing]),
                                      "subtest": [partial]}
                    self.assertEqual(comparison["developer_skips"], {"base": expected_skips, "head": expected_skips})
                    self.assertEqual(comparison["developer_head_failures"], [failed])
                    self.assertEqual(comparison["developer_without_stable_head_pass"], sorted(selectors))
                    self.assertEqual(comparison["developer_without_stable_base_failure"],
                                     sorted([skipped, partial, missing]))

    def test_causal_exception_grades_identically_and_rescore_is_idempotent(self):
        report = score_panel(self.panel())
        developer = report["developer_scores"][self.test_id]
        generated, = report["candidates"]
        self.assertEqual(developer["partial_fix_score"], {"rejected": 1, "total": 1})
        for key in ["partial_fix_score", "identification_bounds", "control_outcomes", "accepts_controls"]:
            self.assertEqual(developer[key], generated[key])
        for row in (developer, generated):
            self.assertEqual(row["variants"]["partial"]["assertion_only_outcome"], "inconclusive")
        self.assertEqual(report, score_panel(deepcopy(report)))

    def test_unmeasured_fault_and_rejected_control_have_separate_denominators(self):
        report = self.panel()
        report["variants"].append({"id": "not_replayed", "role": "partial_fix", "status": "calibration_failed"})
        assert_failure = {"exception": "AssertionError", "in_test_body": True, "detail": "AssertionError: mismatch"}
        report["variants"][1]["developer"]["observations"] = [self.native("failed", assert_failure)]*3
        developer = score_panel(report)["developer_scores"][self.test_id]
        self.assertIsNone(developer["partial_fix_score"])
        self.assertIs(developer["accepts_controls"], False)
        self.assertEqual(developer["partial_fix_outcomes"]["unmeasured"], 1)
        self.assertEqual(developer["identification_bounds"]["partial_fix"], {"minimum": 1, "maximum": 2, "total": 2})

    def test_no_qualified_score_from_missing_or_unattributed_evidence(self):
        for kind in ("legacy_reference", "fixture_error", "runner_error", "unattributed"):
            report = self.panel()
            ref = report["developer_reference"]
            obs = report["variants"][0]["developer"]["observations"]
            if kind == "legacy_reference":
                del ref["p2p"]
            elif kind == "unattributed":
                obs[0]["call_failures"][self.test_id]["production_frames"] = []
            elif kind == "fixture_error":
                obs[0]["setup_or_teardown_errors"] = [self.test_id]
            else:
                obs[0]["exit_code"] = 2
            row = score_panel(report)["developer_scores"][self.test_id]
            self.assertIsNone(row["partial_fix_score"], kind)

    def test_joint_validation_distinguishes_unknown_and_ineligible_references_for_both_origins(self):
        for gate, expected in [(False, "ineligible_reference"), (None, "unknown_reference")]:
            with self.subTest(gate=gate):
                report = self.panel()
                report["developer_reference"]["reference_by_selector"] = (
                    {self.test_id: {"behavioral_candidate": gate}} if gate is False else {}
                )
                report["candidates"][0]["reference"]["behavioral_candidate"] = gate
                scored = score_panel(report)
                for row in [scored["developer_scores"][self.test_id], *scored["candidates"]]:
                    self.assertIs(row["reference_eligible"], gate)
                    self.assertIsNone(row["partial_fix_score"])
                    profile = row["validation_profile"]
                    self.assertIsNone(profile["joint_validation"])
                    self.assertEqual(profile["joint_validation_status"], expected)
                self.assertEqual(report, score_panel(deepcopy(report)))

    def test_unknown_reference_keeps_a_known_bad_variant_as_diagnostic_only(self):
        report = self.panel()
        candidate, = report["candidates"]
        del candidate["reference"]["p2p"]
        candidate["variants"]["partial"]["observations"] = [self.pass_record] * 3
        score_panel(report)
        profile = candidate["validation_profile"]
        self.assertEqual(profile["wrong_detection_bounds"], [0.0, 0.0])
        self.assertEqual(profile["joint_validation_status"], "unknown_reference")
        self.assertIsNone(profile["joint_validation"])

    def test_truncated_replay_and_foreign_evidence_cannot_gain_credit(self):
        report = self.panel()
        report["variants"][0]["developer"]["observations"].pop()
        report["candidates"][0]["variants"]["partial"]["observations"].pop()
        scored = score_panel(report)
        for row in [scored["developer_scores"][self.test_id], *scored["candidates"]]:
            self.assertIsNone(row["partial_fix_score"])
            self.assertEqual(row["partial_fix_outcomes"]["unmeasured"], 1)
        report["variants"][0]["developer"]["instance"] = "r-2"
        with self.assertRaisesRegex(ValueError, "provenance"):
            score_panel(report)

    def test_stale_calibration_label_does_not_hide_truncated_witness(self):
        report = self.panel()
        report["variants"][0]["witness"].pop()
        score_panel(report)
        self.assertEqual(report["status"], "incomplete_panel")
        for row in [report["developer_scores"][self.test_id], *report["candidates"]]:
            self.assertEqual(row["partial_fix_outcomes"]["unmeasured"], 1)

    def test_reference_uses_same_stable_failure_attribution_for_both_origins(self):
        native_base = dict(self.native("failed", self.failure), revision="base")
        native_head = dict(self.native("passed"), revision="head")
        observed = selector_observations([native_base, native_head]*3, self.test_id)
        direct = [dict(self.fail_record, revision="base"), dict(self.pass_record, revision="head")]*3
        for expected, changed in ((True, False), (False, True)):
            if changed:
                observed[0] = {**observed[0], "detail": "ValueError: another"}
                direct[0] = {**direct[0], "detail": "ValueError: another"}
            for data in (observed, direct):
                self.assertIs(reference_verdict(data, SimpleNamespace())["behavioral_candidate"], expected)
