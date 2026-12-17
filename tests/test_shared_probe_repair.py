import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.case import sha
from evalium.provider import Provider


class SharedProbeRepairTests(unittest.TestCase):
    def check_run(self, initial_eligible, repair_eligible):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            captured_reviews = []
            initial = "initial_submission"
            repair = "repaired_submission"
            revision = "branch_revision"

            def respond(**request):
                tools = {tool["function"]["name"] for tool in request["tools"]}
                if tools == {"record_probe"}:
                    tool, arguments = "record_probe", {"gap": None}
                    captured_reviews.append(str(request["messages"]))
                else:
                    tool = "submit_test"
                    if tools == {"submit_test"}:
                        source = repair if "one shared repair submission" in str(request["messages"]) else initial
                    else:
                        source = revision
                    arguments = {"source": source, "behavior": "Check the symbolic relation"}
                message = {"role": "assistant", "content": None, "tool_calls": [{"id": "tool",
                           "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}]}
                return ModelResponse(id="local", choices=[{"message": message, "finish_reason": "tool_calls"}],
                                     usage={"prompt_tokens": 17, "completion_tokens": 10})

            def verify(source, repeats):
                eligible = {initial: initial_eligible, repair: repair_eligible, revision: True}[source.decode()]
                return {"behavioral_candidate": eligible, "stable_flip": eligible,
                        "observations": [{"revision": side, "test": "t",
                                          "status": "passed" if side == "head" or not eligible else "assertion_failure"}
                                         for _ in range(repeats) for side in ("base", "head")]}

            base, head = root / "base", root / "head"
            for p in (base, head):
                p.mkdir()
            (base / "ops.py").write_text("OPERATORS = {}\n")
            (head / "ops.py").write_text("OPERATORS = {\n    'lt': 1,\n    'eq': 2,\n}\n")
            task = SimpleNamespace(issue="Keep comparisons symbolic.", context=[])
            sandbox = SimpleNamespace(case=SimpleNamespace(base=base, head=head, instance=task, patch="public"),
                                      changed={"ops.py": [1, 2, 3]}, verify=verify)
            arms = ("baseline", "guided", "judge")
            with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
                histories = generate_pair(sandbox, Provider("gpt-4o-mini", SecretStr("fixture"), {}), root,
                                          arms=arms, refinement_protocol="repair_probe", direct_draft=True,
                                          draft_dispatch_limit=6, dispatch_limit=6)

            ledger_bytes = (root / "draft/shared-repair.json").read_bytes()
            ledger = json.loads(ledger_bytes)
            anchor = initial if initial_eligible else repair
            anchor_eligible = initial_eligible or repair_eligible
            self.assertEqual(ledger["initial_sha256"], sha(initial.encode()))
            self.assertEqual(ledger["repair_sha256"], None if initial_eligible else sha(repair.encode()))
            self.assertEqual(ledger["anchor_behavioral_candidate"], anchor_eligible)
            self.assertEqual(ledger["anchor_sha256"], sha(anchor.encode()))
            self.assertEqual((ledger["draft_dispatches"], ledger["repair_dispatches"]), (1, int(not initial_eligible)))
            draft_usage = json.loads((root / "draft/usage.json").read_bytes())
            self.assertEqual(draft_usage["dispatch_count"], ledger["draft_dispatches"] + ledger["repair_dispatches"])
            self.assertEqual(draft_usage["dispatch_limit"], 6)
            self.assertEqual(len(captured_reviews), int(anchor_eligible))
            if captured_reviews:
                self.assertIn(anchor, captured_reviews[0])
            for arm in arms:
                first, last = histories[arm]
                self.assertEqual(first["sha256"], ledger["anchor_sha256"])
                self.assertEqual((root / arm / first["artifact"]).read_text(), anchor)
                self.assertEqual((root / arm / last["artifact"]).read_text(), revision)
                protocol = json.loads((root / arm / "protocol.json").read_bytes())
                self.assertEqual(protocol["shared_repair_sha256"], sha(ledger_bytes))
                self.assertEqual(protocol["draft_sha256"], first["sha256"])
            return ledger["status"]

    def test_repaired_candidate_is_forked_and_seen_by_probe(self):
        self.assertEqual(self.check_run(False, True), "repaired")

    def test_failed_repair_still_yields_assigned_arms_and_zero_reviewer_calls(self):
        self.assertEqual(self.check_run(False, False), "repair_ineligible")

    def test_already_behavioral_draft_skips_shared_repair(self):
        self.assertEqual(self.check_run(True, False), "already_eligible")

    def test_empty_draft_and_unsuccessful_repair_keep_their_dispatch_evidence(self):
        from evalium.generation.shared_repair import repair_before_fork

        with TemporaryDirectory() as tmp:
            destination = Path(tmp)
            llm = SimpleNamespace(_dispatches=[0] * 5, _call_limit=6, _submit_only=False)
            source = SimpleNamespace(agent=SimpleNamespace(llm=llm), send_message=lambda _: None)
            reviewer = SimpleNamespace(attempts=[], output=destination, limit=1)
            def consume_only_available_call(_):
                self.assertTrue(llm._submit_only)
                self.assertEqual(llm._call_limit - len(llm._dispatches), 1)
                llm._dispatches.append(0)
            with patch("evalium.generation.shared_repair.run_turn", side_effect=consume_only_available_call) as turn:
                repair_before_fork(source, reviewer, 6)
                ledger = json.loads((destination / "shared-repair.json").read_bytes())
                self.assertEqual(ledger["status"], "no_draft")
                self.assertIsNone(ledger["anchor_sha256"])
                self.assertEqual(ledger["repair_dispatches"], 0)
                turn.assert_not_called()
                reviewer.attempts.append({"sha256": "original", "behavioral_candidate": False,
                                          "observations": [{"status": "passed", "revision": s}
                                                           for s in ("base", "head")]})
                repair_before_fork(source, reviewer, 6)
                turn.assert_called_once()
                ledger = json.loads((destination / "shared-repair.json").read_bytes())
                self.assertEqual(ledger["status"], "repair_not_submitted")
                self.assertEqual(ledger["anchor_sha256"], "original")
                self.assertEqual(ledger["draft_dispatches"] + ledger["repair_dispatches"], 6)
                self.assertIsNone(ledger["repair_sha256"])
