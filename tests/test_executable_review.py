import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evalium.case import sha
from evalium.discrimination import shared_feedback_edit
from evalium.experiment import load_experiment
from evalium.generation.behavior_judge import feedback, review_draft
from evalium.generation.review_probes import (
    check_gap,
    conversion,
    public_rivals,
    review_with_probe,
)

ROOT = Path(__file__).resolve().parents[1]


class ExecutableReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        base, head = (self.root / name for name in ("base", "head"))
        for p in (base, head):
            p.mkdir()
        path = "ops.py"
        (base / path).write_text("OPS = {}\n")
        (head / path).write_text("OPS = {\n    'lt': 1,\n    'eq': 2,\n}\n")
        self.box = Mock(
            case=SimpleNamespace(
                base=base,
                head=head,
                patch="public",
                instance=SimpleNamespace(issue="Keep equality symbolic."),
            ),
            changed={path: [1, 2, 3, 4]},
        )
        self.rivals = public_rivals(self.box)
        self.rival = next(r for r in self.rivals.values() if "'eq'" in r.change)
        self.draft = {"behavioral_candidate": True, "observations": [{"test": "t"}]}
        self.proposal = {
            "status": "gap",
            "probe": "fixture",
            "rival_id": self.rival.describe()["id"],
        }

    def test_only_public_syntactically_valid_partial_edits(self):
        self.assertEqual(len(self.rivals), 2)
        self.assertIn(b"'lt'", self.rival.content)
        self.assertNotIn(b"'eq'", self.rival.content)
        self.assertFalse(
            shared_feedback_edit(
                self.box.case.head, [("ops.py", self.rival.describe()["id"])]
            )
        )
        (self.box.case.head / "ops.py").write_bytes(self.rival.content)
        self.assertTrue(
            shared_feedback_edit(
                self.box.case.head, [("ops.py", self.rival.describe()["id"])]
            )
        )

    def test_bad_reference_or_invented_edit_never_reaches_writer(self):
        self.box.verify.return_value = {"behavioral_candidate": False}
        with patch(
            "evalium.generation.behavior_judge.review_draft",
            return_value=self.proposal.copy(),
        ):
            rejected = review_with_probe(None, self.box, self.draft, b"draft")
        self.assertEqual(rejected["status"], "invalid_reference")
        self.assertEqual(feedback(rejected), "")
        with patch(
            "evalium.generation.behavior_judge.review_draft",
            return_value={**self.proposal, "rival_id": "invented"},
        ):
            self.assertEqual(
                review_with_probe(None, self.box, self.draft, b"draft")["status"],
                "unknown_rival",
            )

    def test_screened_but_unselected_revision_is_attributed_separately(self):
        draft, revision = b"draft", b"revision"
        head = [{"test": "t"}]
        attempts = [
            {
                "behavioral_candidate": True,
                "observations": head,
                "sha256": sha(s),
                "artifact": f"{i}.py",
            }
            for i, s in enumerate((draft, revision))
        ]
        (self.root / "1.py").write_bytes(revision)
        review = {
            **self.proposal,
            "execution": {
                "status": "confirmed",
                "draft_sha256": sha(draft),
                "draft": {"outcome": "accepted"},
            },
        }
        (self.root / "behavior-review.json").write_text(json.dumps(review))
        with (
            patch("evalium.generation.review_probes.variant_worker"),
            patch(
                "evalium.generation.review_probes.observe_twice",
                return_value={"outcome": "rejected"},
            ),
        ):
            observed = conversion(self.box, self.root, attempts, attempts[0])
        self.assertEqual(observed["selected_outcome"], "accepted")
        self.assertEqual(observed["attempts"][sha(revision)]["outcome"], "rejected")

    def test_adding_reviewer_preserves_matched_draft_and_revision_limits(self):
        from evalium.benchmark import run_paired

        for judge, mode in ((False, "matched"), (True, "matched"), (True, "probe")):
            folder = self.root / (mode + str(judge))
            (folder / "draft").mkdir(parents=True)
            (folder / "draft/usage.json").write_text(
                json.dumps(
                    {"calls": [], "estimated_cost_usd_without_cache_discount": 0}
                )
            )
            with patch("evalium.agent.generate_pair", return_value={}) as generate:
                run_paired(
                    None,
                    None,
                    folder,
                    {"instance": "fixture"},
                    judge=judge,
                    refinement_protocol=mode,
                )
            kwargs = generate.call_args.kwargs
            self.assertTrue(kwargs["direct_draft"])
            self.assertEqual(
                (kwargs["dispatch_limit"], kwargs["draft_dispatch_limit"]), (6, 6)
            )
            self.assertEqual(kwargs["refinement_protocol"], mode)

    def test_probe_tool_schema_and_prompt_are_selected_for_that_mode_only(self):
        llm = Mock(_dispatches=[])
        call = SimpleNamespace(name="record_probe", arguments='{"gap":null}')
        llm.generate.return_value = SimpleNamespace(
            message=SimpleNamespace(tool_calls=[call]),
            id="mock",
            raw_response=SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="tool_calls")]
            ),
        )
        result = review_draft(
            llm, "issue", "diff", "draft", rivals=[self.rival.describe()]
        )
        self.assertEqual(result["status"], "abstain")
        self.assertEqual(llm.generate.call_args.kwargs["tools"][0].name, "record_probe")
        for filename, mode in (("wave1", "matched"), ("probe-dev", "probe")):
            plan, _, manifest = load_experiment(
                ROOT / "experiments/coverage-pilot" / (filename + ".toml")
            )
            self.assertEqual(plan.refinement_protocol, mode)
            self.assertEqual(
                "executable_review.md" in manifest["prompts"]["asset_sha256"],
                plan.judge,
            )
