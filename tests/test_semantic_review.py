"""Semantic acceptance is human evidence and is tracked separately from a flip."""
import json
from pathlib import Path
import tempfile
import unittest

from evalium.case import sha
from evalium.results import marginal_credit, write_json
from evalium.review import fingerprint, prepare_packet, score_reviews, test_excerpt as excerpt, validated_packet
from evalium.review_calibration import calibrate


class SemanticReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        frozen = self.root / "frozen"
        frozen.mkdir()
        source = "class Check:\n    def test_value(self):\n        self.assertEqual(value(), 7)\n"
        (frozen / "candidate.py").write_text(source)
        item = {"instance": "toy", "arm": "guided", "model": "secret-label", "guided": True,
                "candidate_sha256": sha(source.encode()), "candidate": "candidate.py", "report": "report.json"}
        report = {"instance": "toy", "candidate_sha256": item["candidate_sha256"],
                  "generation": {k: item[k] for k in ("arm", "model", "guided")},
                  "score": {"behavioral_candidate": True, "p2p": {"passed": True},
                            "observations": [{"revision": "base", "test": "test_candidate.Check.test_value",
                                              "exception": "AssertionError", "detail": "Traceback\nAssertionError: 6 != 7"}]}}
        write_json(frozen / "report.json", report)
        item["report_sha256"] = sha((frozen / "report.json").read_bytes())
        write_json(frozen / "freeze.json", [item])
        comparison = {"instance": "toy", "developer_relevant_tests": ["suite.py::test_other"],
                      "review_sources": {"suite.py::test_other": "def test_other():\n    assert value() == 7"},
                      "developer": {"base": [{"call_failures": {"suite.py::test_other": {
                          "exception": "AssertionError", "message": "6 != 7"}}}]}}
        self.public = [{"instance_id": "toy", "problem_statement": "Return seven.", "patch": "delta"}]
        self.comparison = comparison
        prepare_packet(frozen, self.public, [comparison], self.root / "review")
        self.form = json.loads((self.root / "review/ratings-template.json").read_text())
        self.packet = json.loads((self.root / "review/packet.json").read_text())
        self.summary = {"cohort": {"model": "secret-label", "arms": ["guided"]}, "instances": [
            {"instance": "toy", "arms": {"guided": {"candidate_passed": True, "status": "evaluated", "marginal_fraction": 0.5}}},
            {"instance": "other", "arms": {"guided": {"candidate_passed": False, "status": "no_shared_draft", "marginal_fraction": 0.0}}}]}
        write_json(self.root / "results.json", {"models": {"first": self.summary}})

    def ballot(self, name, relation):
        form = json.loads(json.dumps(self.form))
        form["reviewer"] = name
        for vote in form["ratings"].values():
            vote.update(relation=relation, expectation_basis="issue", failure_cause="intended_behavior",
                        behaviors=["returns_seven"], rationale="Public issue requires the observed return value.")
        path = self.root / (name + ".json")
        write_json(path, form)
        return path

    def test_human_acceptance_and_paired_behavior_overlap(self):
        self.assertNotIn("secret-label", json.dumps(self.packet))
        self.assertNotIn("operator-key", json.dumps(self.packet))
        self.assertNotIn("Traceback", json.dumps(self.packet))
        result = score_reviews(self.root, [self.ballot("alice", "direct")])
        self.assertEqual(result["summaries"][0]["confirmed_meaningful"], 1)
        self.assertEqual(result["summaries"][0]["assigned"], 2)
        self.assertEqual(result["summaries"][0]["audited_marginal_coverage_mean"], 0.25)
        self.assertEqual(result["behavior_overlap_for_reviewed_offline_subset"][0]["shared"], ["returns_seven"])

    def test_no_ballots_leaves_all_visible_candidates_pending(self):
        report = score_reviews(self.root, [])
        self.assertEqual(report["reviewers"], [])
        self.assertTrue(all(item["decision"] == "pending" for item in report["items"].values()))
        self.assertEqual(report["generated_screen_calibration"]["acceptance_bounds_over_screen_positives"], [0, 1])

    def test_disagreement_and_blank_ratings_stay_unresolved(self):
        a, b = self.ballot("alice", "direct"), self.ballot("bob", "unrelated")
        result = score_reviews(self.root, [a, b])
        self.assertEqual(result["summaries"][0]["counts"]["disputed"], 1)
        self.assertFalse(result["behavior_overlap_for_reviewed_offline_subset"])
        self.form["reviewer"] = "alice"
        write_json(a, self.form)
        self.assertEqual(score_reviews(self.root, [a])["summaries"][0]["counts"]["pending"], 1)

    def test_unrated_is_pending_and_does_not_count_against_inter_reviewer_agreement(self):
        a, b = self.ballot("a", "direct"), self.ballot("b", "direct")
        record = json.loads(a.read_bytes())
        for vote in record["ratings"].values():
            vote.update(unrated="invalid_checklist", relation="uncertain", expectation_basis="unknown",
                        failure_cause="uncertain")
        write_json(a, record)
        result = score_reviews(self.root, [a, b])
        self.assertTrue(all(r["decision"] == "pending" for r in result["items"].values()))
        agreement, = result["generated_screen_calibration"]["agreement_before_consensus"]
        self.assertEqual(agreement["co_rated"], 0)
        self.assertIsNone(agreement["agreement_fraction"])

    def test_manifest_judges_run_after_freeze_and_resume_from_checkpoints(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from evalium.experiment import evaluate_frozen, load_experiment

        root = self.root
        config = root / "plan.toml"
        config.write_text("""
version = 1
instances = ["toy"]
contrast = "off"
compare_originals = false
writer_interventions = ["behavioral_selection"]
[[models]]
label = "m"
model = "secret-label"
budget_usd = 1
[[semantic_judges]]
label = "j"
model = "reviewer"
reviewer = "model-one"
tool_choice = "auto"
budget_usd = 1
""")
        plan, panels, manifest = load_experiment(config)
        assert manifest["maximum_estimated_budget_usd"] == 2
        assert manifest["prompts"]["review_protocol_sha256"]
        assert manifest["prompts"]["selection_sha256"]
        provider = Mock(model="reviewer", token_rate=lambda _: 0, pricing={},
                        reserved_dispatch_cost_usd=lambda n: 0)
        packet = dict(status="ok", scenarios=[], blind_expected="seven")
        vote = dict(relation="direct", expectation_basis="issue", failure_cause="intended_behavior",
                    confidence=0.9, behaviors=["seven"], rationale="The issue asks for seven.")
        clean = dict(status="clean", hits=[], scanned_files=1, public_source_matches=[])
        with patch("evalium.leakage.audit_experiment", return_value=clean), \
                patch("evalium.experiment.semantic.Provider.load", return_value=provider), \
                patch("evalium.semantic_judge.create_model", return_value=SimpleNamespace(_dispatches=[])), \
                patch("evalium.semantic_judge.build_checklist", return_value=packet) as build, \
                patch("evalium.semantic_judge._call", return_value=(vote, None)) as call:
            for reused in (0, 3):
                report = evaluate_frozen(plan, panels, root, root, {"models": {"m": self.summary}}, True)
                assert report["semantic_review"]["status"] == "scored"
                assert report["semantic_review"]["judges"]["j"]["reused_checkpoints"] == reused
                assert report["stage"] == "complete"
            assert call.call_count == 2 and build.call_count == 1

    def test_majority_is_not_unanimous_calibration(self):
        ballots = [self.ballot("one", "direct"), self.ballot("two", "direct"), self.ballot("three", "adjacent")]
        result = score_reviews(self.root, ballots, aggregation="majority")
        self.assertEqual(result["summaries"][0]["counts"]["accepted"], 1)
        self.assertEqual(result["generated_screen_calibration"]["consensus_accepted"], 0)
        self.assertEqual(score_reviews(self.root, ballots)["summaries"][0]["counts"]["disputed"], 1)
        self.assertFalse(result["behavior_overlap_for_reviewed_offline_subset"])

    def test_only_double_reviewed_generated_references_reach_promptfoo(self):
        target = self.root / "cases.json"
        alice = self.ballot("alice", "direct")
        for ballots in ([alice], [alice, self.ballot("bob", "unrelated")]):
            with self.assertRaisesRegex(ValueError, "unanimous"):
                score_reviews(self.root, ballots, promptfoo_tests=target)
            self.assertFalse(target.exists())
            audit = score_reviews(self.root, ballots)["generated_screen_calibration"]
            self.assertIsNone(audit["acceptance_among_resolved"])
            self.assertEqual(audit["acceptance_bounds_over_screen_positives"], [0, 1])
        report = score_reviews(self.root, [alice, self.ballot("bob", "direct")], promptfoo_tests=target)
        case, = json.loads(target.read_text())
        self.assertEqual(case["assert"], [{"type": "equals", "value": "accepted"}])
        evidence = json.loads(case["vars"]["evidence"])
        self.assertEqual(set(evidence), {"issue", "production_diff", "source", "base_failure"})
        self.assertEqual(evidence["issue"], "Return seven.")
        audit = report["generated_screen_calibration"]
        self.assertEqual(audit["screen_positives"], 1)
        self.assertEqual(audit["acceptance_bounds_over_screen_positives"], [1, 1])
        self.assertIsNone(audit["agreement_before_consensus"][0]["cohens_kappa"])
        with self.assertRaises(FileExistsError):
            score_reviews(self.root, [alice, self.ballot("bob", "direct")], promptfoo_tests=target)

    def test_pairwise_agreement_and_unresolved_bounds_use_unique_evidence(self):
        labels = [("accepted", "accepted"), ("rejected", "rejected"), ("accepted", "rejected"),
                  ("uncertain", "uncertain"), ("accepted", None)]
        outcomes, owners = {}, {}
        decisions = ["accepted", "rejected", "disputed", "uncertain", "pending"]
        for code, ((left, right), decision) in enumerate(zip(labels, decisions)):
            ratings = {"a": {"decision": left}}
            if right:
                ratings["b"] = {"decision": right}
            outcomes[code] = {"decision": decision, "ratings": ratings}
            owners[code] = [{"origin": "generated"}, {"origin": "generated"}]
        audit, references = calibrate(outcomes, owners, ["a", "b"])
        pair, = audit["agreement_before_consensus"]
        self.assertEqual(pair["co_rated"], 4)
        self.assertEqual(pair["agreement_fraction"], 0.75)
        self.assertAlmostEqual(pair["cohens_kappa"], 7 / 11)
        self.assertEqual(audit["acceptance_among_resolved"], 0.5)
        self.assertEqual(audit["acceptance_bounds_over_screen_positives"], [0.2, 0.8])
        self.assertEqual(references, {0: "accepted", 1: "rejected"})

    def test_tampered_packet_is_rejected(self):
        write_json(self.root / "review/packet.json", {**self.packet, "version": 42})
        with self.assertRaisesRegex(ValueError, "changed"):
            score_reviews(self.root, [self.ballot("alice", "direct")])

    def test_operator_key_cannot_assign_a_frozen_candidate_to_another_model(self):
        path = self.root / "review/operator-key.json"
        key = json.loads(path.read_text())
        owner = next(o for group in key["owners"].values() for o in group if o["origin"] == "generated")
        owner["model"] = "different-model"
        write_json(path, key)
        with self.assertRaisesRegex(ValueError, "attribution"):
            score_reviews(self.root, [self.ballot("alice", "direct")])

    def test_per_item_attribution_cannot_be_swapped_removed_or_duplicated(self):
        path = self.root / "review/operator-key.json"
        original = path.read_text()
        for edit in ("swap", "remove", "duplicate", "replace_selector"):
            with self.subTest(edit=edit):
                key = json.loads(original)
                owners = key["owners"]
                a, b = owners
                if edit == "swap":
                    owners[a], owners[b] = owners[b], owners[a]
                elif edit == "remove":
                    owners.pop(a)
                elif edit == "duplicate":
                    owners[b].append(owners[b][0])
                else:
                    next(o for group in owners.values() for o in group
                         if o["origin"] == "developer")["selector"] = "suite.py::other"
                write_json(path, key)
                with self.assertRaisesRegex(ValueError, "attribution"):
                    validated_packet(self.root)

    def test_frozen_sources_are_rechecked_even_when_packet_is_rehashed(self):
        item = next(iter(self.packet["items"].values()))
        item["base_failure"]["message"] = "forged"
        write_json(self.root / "review/packet.json", self.packet)
        path = self.root / "review/operator-key.json"
        key = json.loads(path.read_text())
        key["packet_id"] = fingerprint(self.packet)
        write_json(path, key)
        with self.assertRaisesRegex(ValueError, "attribution"):
            validated_packet(self.root)

    def test_indistinguishable_sources_keep_both_owners(self):
        generated = next(item for item in self.packet["items"].values() if "test_value" in item["source"])
        selector, = self.comparison["developer_relevant_tests"]
        self.comparison["review_sources"][selector] = generated["source"]
        self.comparison["developer"]["base"][0]["call_failures"][selector] = generated["base_failure"]
        dest = self.root / "deduplicated"
        dest.mkdir()
        (dest / "frozen").symlink_to(self.root / "frozen")
        prepare_packet(dest / "frozen", self.public, [self.comparison], dest / "review")
        packet, key = validated_packet(dest)
        self.assertEqual(len(packet["items"]), 1)
        owners, = key["owners"].values()
        self.assertCountEqual([owner["origin"] for owner in owners], ["generated", "developer"])
        self.assertNotIn("secret-label", json.dumps(packet))
        self.assertNotIn(selector, json.dumps(packet))

    def test_legacy_pilot_symlink_validates_owners_and_scores_only_available_evidence(self):
        (self.root / "developer").mkdir()
        path = self.root / "developer/comparison.json"
        write_json(path, [self.comparison])
        pilot = self.root / "isolated"
        (pilot / "review").mkdir(parents=True)
        (pilot / "frozen").symlink_to(self.root / "frozen")
        write_json(pilot / "review/packet.json", self.packet)
        key = json.loads((self.root / "review/operator-key.json").read_text())
        key.pop("developer_evidence_sha256")
        write_json(pilot / "review/operator-key.json", key)
        ballot = self.ballot("alice", "direct")
        report = score_reviews(pilot, [ballot])
        self.assertEqual(report["scope"], "packet_only")
        self.assertIsNone(report["summaries"])
        self.assertIsNone(report["behavior_overlap_for_reviewed_offline_subset"])
        self.assertEqual(report["generated_screen_calibration"]["screen_positives"], 1)
        self.assertEqual(report["items"], score_reviews(self.root, [ballot])["items"])
        self.assertFalse((pilot / "results.json").exists())
        self.comparison["review_sources"]["suite.py::test_other"] = "changed"
        write_json(path, [self.comparison])
        with self.assertRaisesRegex(ValueError, "attribution"):
            validated_packet(pilot)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "attribution"):
            validated_packet(pilot)

    def test_missing_results_are_distinct_from_invalid_results(self):
        from evalium.cli import build_parser, run_command

        path = self.root / "results.json"
        path.unlink()
        target = self.root / "score.json"
        parser = build_parser()
        args = parser.parse_args(["--output", str(target), "review-score", str(self.root),
                                  str(self.ballot("alice", "direct"))])
        self.assertEqual(run_command(args, parser), 0)
        self.assertEqual(json.loads(target.read_text())["scope"], "packet_only")
        path.write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            score_reviews(self.root, [])
        valid_run = {"models": {"first": self.summary}}
        self.summary["instances"][0]["arms"]["guided"]["candidate_passed"] = False
        write_json(path, valid_run)
        with self.assertRaisesRegex(ValueError, "assignment"):
            score_reviews(self.root, [])
        self.summary["instances"].pop(0)
        write_json(path, valid_run)
        with self.assertRaisesRegex(ValueError, "assignment"):
            score_reviews(self.root, [])

    def test_excerpt_resolves_decorated_parametrized_methods(self):
        (self.root / "test_file.py").write_text("class TestOne:\n    @decorator\n    def test_a(self):\n        assert 1\n")
        source = excerpt(self.root, "test_file.py::TestOne::test_a[case]")
        self.assertIn("@decorator", source)
        self.assertNotIn("class TestOne", source)
        tests = self.root / "tests"
        tests.mkdir()
        source = "class Case:\n    def test_a(self):\n        assert 1\n"
        (tests / "sample.py").write_text(source)
        self.assertEqual(excerpt(self.root, "test_a (sample.Case)"), source.split("\n", 1)[1].rstrip())

    def test_marginal_credit_distinguishes_zero_from_unavailable(self):
        record = {"preflight": [{"revision": "head", "status": "passed",
                                 "changed_lines": {"calc.py": {"eligible": [1, 2], "hit": [1]}}}]}
        self.assertEqual(marginal_credit(record, {"status": "no_shared_draft"}, False)[0], 0)
        self.assertIsNone(marginal_credit(record, {}, False)[0])
        self.assertEqual(marginal_credit(record, {"status": "evaluated", "changed_lines": 2, "marginal_hit": 1}, True)[0], .5)
        record["preflight"][0]["coverage_measured"] = False
        self.assertIsNone(marginal_credit(record, {"status": "no_shared_draft"}, False)[0])

    def test_exact_paired_result_uses_only_observed_pairs(self):
        from collections import Counter
        from evalium.results import paired_flip_statistics
        result = paired_flip_statistics(Counter(both=4, right_only=6, missing_or_unevaluated=3))
        self.assertEqual(result["evaluated_pairs"], 10)
        self.assertEqual(result["right_minus_left_candidate_rate"], 0.6)
        self.assertEqual(result["exact_mcnemar_p"], 0.03125)
        self.assertIsNone(paired_flip_statistics(Counter())["exact_mcnemar_p"])

    def test_branch_feedback_and_selection_on_equal_line_coverage(self):
        from evalium.agent import branch_feedback, coverage_feedback, select_candidate
        def attempt(arcs, body_lines):
            head = {"revision": "head", "status": "passed",
                    "changed_lines": {"calc.py": {"eligible": [1, 2], "hit": [1, 2]}},
                    "test_body_changed_lines": {"calc.py": {"eligible": [1, 2], "hit": body_lines}},
                    "test_body_changed_branches": {"calc.py": {"eligible": [[2, 3], [2, 4]], "hit": arcs}}}
            return {"behavioral_candidate": True, "observations": [head, head]}
        a = attempt([[2, 3]], [2])
        b = attempt([[2, 3], [2, 4]], [2])
        self.assertEqual(branch_feedback(a), [{"file": "calc.py", "from": 2, "to": 4}])
        self.assertEqual(coverage_feedback(a), [{"file": "calc.py", "line": 1}])
        self.assertIs(select_candidate([a, b])[0], b)
        self.assertIs(select_candidate([b, a], prefer_revision_on_tie=True)[0], b)

    def test_usage_summary_keeps_partial_charges_and_cache_subsets(self):
        from evalium.results import summarize
        cohort = self.root / "cohort"
        case = cohort / "toy"
        case.mkdir(parents=True)
        write_json(cohort / "cohort.json", {"instances": ["toy"], "arms": ["guided"],
                                            "model": "m", "dataset_revision": "rev"})
        write_json(case / "result.json", {"instance": "toy", "dataset_revision": "rev", "phase": "paired_generation",
                                         "status": "error", "runs": []})
        (case / "draft").mkdir()
        write_json(case / "draft/usage.json", {"model": "m", "calls": [{"prompt_tokens": 10, "cache_read_tokens": 3,
                                                "completion_tokens": 2, "reasoning_tokens": 1}],
            "dispatch_count": 2, "usage_complete": False, "estimated_cost_usd_without_cache_discount": None,
            "reported_subtotal_usd_without_cache_discount": .01, "estimated_cost_usd_with_cache_rates": None})
        summary = summarize(cohort)
        self.assertEqual(summary["reported_token_totals"]["prompt_tokens"], 10)
        self.assertEqual(summary["known_estimated_usd"], .01)
        self.assertEqual(summary["instances"][0]["stage_usage"]["draft"]["dispatch_count"], 2)
        self.assertEqual(summary["missing_cache_adjusted_estimates"], [["toy", "draft"], ["toy", "guided"]])

    def test_paired_scope_requires_the_same_changed_decisions(self):
        from evalium.results import paired_scopes
        metric = "test_body_changed_branches"
        def result(hit, digest):
            return {"candidate_passed": True, "coverage_scopes": {
                metric: {"hit": hit, "eligible": 2, "denominator_sha256": digest}}}
        pairs = [(result(1, "same"), result(2, "same")), (result(1, "left"), result(0, "right"))]
        self.assertEqual(paired_scopes(pairs)[metric], {"comparable_valid_pairs": 1, "mean_paired_delta": .5})
