import tempfile
import unittest
from pathlib import Path

from evalium.benchmark import generation_arms
from evalium.generation.contract_review import historical_challenges
from evalium.generation.writer_context import repair_context


class HistoricalReview(unittest.TestCase):
    def test_repair_grounds_missing_import_in_base_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "test_usage.py").write_text("from valid.module import Reader\nreader = Reader()\n")
            draft = {"observations": [
                {"revision": side, "status": "load_error", "exception": "ImportError",
                 "detail": "cannot import name 'Reader'"} for side in ("base", "head")]}
            info = repair_context(base, "from wrong import Reader\nr = Reader()", draft)
            self.assertEqual(info["failure"]["revision"], "head")
            self.assertIn("from valid.module import Reader", info["examples"][0]["lines"])
            self.assertEqual(info["examples"][0]["path"], "test_usage.py")

    def test_history_requires_both_evidence_sources_and_excludes_training_case(self):
        patch = "+    yield mapping.copy()"
        self.assertTrue(historical_challenges("new", "Iterator reuses dictionaries", patch))
        self.assertFalse(historical_challenges("new", "Iterator reuses dictionaries", "+    return 3"))
        self.assertFalse(historical_challenges("new", "Invalid dimensions", patch))
        self.assertFalse(historical_challenges("sympy__sympy-20154", "Iterator reuses dictionaries", patch))

    def test_ablation_arms_and_noise(self):
        self.assertEqual(generation_arms(judge=True, refinement_protocol="historical"),
                         ["baseline", "guided", "repair", "review", "judge"])
        info = repair_context(Path("."), "", {"observations": [{"status": "timeout"}]})
        self.assertFalse(info["queries"])

    def test_rank_prefers_base_test_for_the_changed_module_even_after_other_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("test_a.py", "test_reader.py"):
                (base / name).write_text("from lib import Reader\nReader()\n")
            draft = {"observations": [{"revision": side, "status": "passed"} for side in ("head", "base")]}
            result = repair_context(base, "from lib import Reader\nReader()", draft,
                                    changed_paths=["lib/reader.py"])
            self.assertEqual(result["examples"][0]["path"], "test_reader.py")

    def test_sdk_only_supplies_historical_examples_to_the_assigned_reviewer(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch

        from litellm import ModelResponse
        from pydantic import SecretStr
        from evalium.agent import generate_pair
        from evalium.provider import Provider

        reviewer_inputs = []
        writer_inputs = []
        source = "from arrays import snapshots\nsnapshots()"
        def answer(**request):
            tool = "submit_test"
            args = {"source": source, "behavior": "Retain independent snapshots"}
            if request["tools"][0]["function"]["name"] == "record_contract":
                tool, args = "record_contract", {"gap": None}
                reviewer_inputs.append(str(request["messages"]))
            else:
                writer_inputs.append(str(request["messages"]))
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}
            return ModelResponse(id="response", choices=[{"message": message, "finish_reason": "tool_calls"}],
                                 usage={"prompt_tokens": 30, "completion_tokens": 10})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test_arrays.py").write_text("from arrays import snapshots\nsnapshots()\n")
            task = SimpleNamespace(instance_id="new", issue="The snapshots() iterator reuses mutable values", context=[])
            sandbox = SimpleNamespace(case=SimpleNamespace(instance=task, head=root, base=root,
                                                           patch="+    yield value.copy()"),
                                      changed={"arrays.py": [1]},
                                      verify=lambda *args, **kwargs: {"behavioral_candidate": False,
                                          "observations": [{"revision": s, "status": "passed"} for s in ("base", "head")]})
            arms = generation_arms(judge=True, refinement_protocol="historical")
            with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answer):
                generate_pair(sandbox, Provider("gpt-4o-mini", SecretStr("fixture"), {}), root, arms,
                              direct_draft=True, dispatch_limit=6, draft_dispatch_limit=6,
                              refinement_protocol="historical")
            self.assertEqual(len(reviewer_inputs), 2)
            self.assertNotIn("historical_hypotheses_to_check_against_issue", reviewer_inputs[0])
            self.assertIn("retained value", reviewer_inputs[1])
            from hashlib import sha256
            artifact = (root / "draft" / "base-usage.json").read_bytes()
            self.assertEqual(json.loads(artifact)["example"]["path"], "test_arrays.py")
            self.assertIn("Pre-PR test usage for the shared draft", writer_inputs[0])
            self.assertIn("test_arrays.py", writer_inputs[0])
            self.assertEqual(json.loads((root / "draft" / "usage.json").read_bytes())["dispatch_count"], 1)
            drafts = set()
            for arm in arms:
                protocol = json.loads((root / arm / "protocol.json").read_bytes())
                drafts.add(protocol["draft_sha256"])
                self.assertEqual(protocol["draft_base_usage_sha256"], sha256(artifact).hexdigest())
                self.assertIn("draft_usage.md", protocol["prompts"]["asset_sha256"])
                self.assertEqual("test_arrays.py" in protocol["revision_prompt"], arm in {"repair","review","judge"})
                usage = json.loads((root / arm / "usage.json").read_bytes())
                self.assertEqual(usage["dispatch_limit"], 6)
                self.assertEqual(usage["dispatch_count"], 2 if arm in {"review","judge"} else 1)
            self.assertEqual(len(drafts), 1)


class DraftContextAudit(unittest.TestCase):
    def test_every_fork_is_bound_to_the_scanned_draft_context(self):
        import json
        from hashlib import sha256
        from evalium.leakage.inventory import _draft_context_errors
        from evalium.leakage.markers import _scan_files

        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "pr"
            (case / "draft").mkdir(parents=True)
            (case / "guided").mkdir()
            source = case / "draft" / "base-usage.json"
            branches = ["guided"]
            self.assertTrue(_draft_context_errors(case, branches))
            raw = b'{"revision":"base","status":"no_cited_call","queries":[]}'
            source.write_bytes(raw)
            (case / "guided" / "protocol.json").write_text(json.dumps({
                "draft_base_usage_sha256": sha256(raw).hexdigest()}))
            self.assertIn(source, _scan_files(case))
            self.assertEqual(_draft_context_errors(case, branches), [])
            source.write_bytes(raw + b" ")
            self.assertTrue(_draft_context_errors(case, branches))
