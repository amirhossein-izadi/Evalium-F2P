"""Model-free coverage of the Hormouz chat dispatch and usage accounting."""
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from litellm import ModelResponse
from openhands.sdk import LLM
from openhands.sdk.llm.utils.metrics import TokenUsage
from pydantic import SecretStr

from evalium.agent import (BudgetedLLM, CandidateReviewer, ReadSource, SubmitTest,
                           create_conversation, generate_pair, run_turn, save_usage, source_context)
from evalium.observability.journal import recording, status
from evalium.provider import ITERATIONS_PER_TURN, TURNS, Provider

INPUT_LIMIT = 32768
OUTPUT_LIMIT = 1800


def priced_model(**rates):
    return Provider("gpt-4o-mini", SecretStr("offline"),
                    {"unit": "token", "prompt": 0.000002, "completion": 0.000008, **rates},
                    input_cap=INPUT_LIMIT, output_cap=OUTPUT_LIMIT)


class DispatchTests(unittest.TestCase):
    def test_native_tool_calls_and_context_reach_each_fork(self):
        def response(name, arguments, number):
            tool_call = {"id": f"tool-{number}", "type": "function",
                         "function": {"name": name, "arguments": json.dumps(arguments)}}
            return ModelResponse(id=f"mock-{number}", choices=[{"finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]}}],
                usage={"prompt_tokens": 100, "completion_tokens": 10})

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "module.py").write_text("VALUE = 7")
            (root / "README.md").write_text("The public value is seven.")
            task = SimpleNamespace(issue="Return seven.", context=["module.py"])
            sandbox = SimpleNamespace(case=SimpleNamespace(head=root, base=root, instance=task, patch="public delta"),
                verify=lambda source, repeats: {"behavioral_candidate": False, "observations": [
                    {"revision": "base", "status": "passed"}, {"revision": "head", "status": "passed"}]})
            answers = [response("find_base_examples", {"corpus": "docs", "query": "public value"}, 8),
                       response("read_source", {"path": "module.py"}, 0)]
            for number, arm in enumerate(("draft", "baseline", "guided"), 1):
                answers.append(response("submit_test", {"behavior": "Check the public return value",
                                                       "source": f"# {arm}"}, number))
            with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answers) as send:
                histories = generate_pair(sandbox, priced_model(), root)
            self.assertEqual(send.call_count, 5)
            observed = [m for m in send.call_args_list[1].kwargs["messages"] if m["role"] == "tool"]
            self.assertIn("The public value is seven.", str(observed))
            for call in send.call_args_list:
                self.assertIn("find_base_examples", [tool["function"]["name"] for tool in call.kwargs["tools"]])
                system = next(msg for msg in call.kwargs["messages"] if msg["role"] == "system")
                self.assertIn('Paths available to read_source (1 of 1): ["module.py"]', str(system["content"]))
                self.assertIn("Input partition.", str(system["content"]))
            fork_inputs = send.call_args_list[-1].kwargs["messages"]
            self.assertIn("passes_on_both", str([m["content"] for m in fork_inputs if m["role"] == "tool"]))
            ids = set()
            for arm in ("draft", "baseline", "guided"):
                turn, = json.loads((root / arm / "usage.json").read_bytes())["sdk_turns"]
                self.assertEqual(turn["execution_status"], "finished")
                self.assertEqual(turn["tool_actions"], {"find_base_examples": 1, "read_source": 1, "submit_test": 1}
                                 if arm == "draft" else {"submit_test": 1})
                ids.add(turn["conversation_id"])
                if arm != "draft":
                    self.assertEqual(len(histories[arm]), 2)
                    self.assertEqual((root / arm / "candidate-2.py").read_text(), f"# {arm}")
            self.assertEqual(len(ids), 3)

    def test_source_index_bounds_the_system_hint(self):
        allowed = [f"pkg/{i:05d}.py" for i in range(500)]
        note = source_context(allowed, "core").system_message_suffix
        self.assertLess(len(note), 2150)
        self.assertIn("of 500", note)
        self.assertNotIn(allowed[-1], note)
        self.assertIn('path=""', note)

    def test_core_profile_and_template_data_boundary(self):
        from evalium.generation.prompts import prompt_manifest, render

        self.assertNotIn("Input partition.", source_context([], "core").system_message_suffix)
        self.assertNotIn("testing.md", prompt_manifest("core")["asset_sha256"])
        self.assertIn("testing.md", prompt_manifest("testing")["asset_sha256"])
        draft = render("draft", issue="literal $patch", patch="diff with ${issue} and braces {}")
        self.assertIn("Issue: literal $patch", draft)
        self.assertIn("diff with ${issue} and braces {}", draft)

    def test_writer_tool_digest_tracks_source_and_registration(self):
        from evalium.generation.prompts.rendering import writer_tool_digest

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "evalium.generation" / "tools"
            tools.mkdir(parents=True)
            environment = root / "evalium.environments"
            environment.mkdir()
            (environment / "issue_text.py").write_text("initial issue rendering")
            (tools.parent / "request_policy.py").write_text("initial request settings")
            access = tools.parent / "access_context.py"
            access.write_text("initial symbol extraction")
            runtime = tools.parent / "runtime.py"
            runtime.write_text("register reader")
            tool = tools / "issue.py"
            tool.write_text("read initial issue")
            with patch("evalium.generation.prompts.rendering.files", side_effect=lambda name: root / name):
                digest = writer_tool_digest.__wrapped__
                first = digest()
                runtime.write_text("register reader and issue reader")
                second = digest()
                tool.write_text("read and page issue")
                third = digest()
                access.write_text("include parameter prefix")
                fourth = digest()
        self.assertEqual(len({first, second, third, fourth}), 4)

    def test_native_fork_keeps_parent_call_context_when_given_parent_agent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = SimpleNamespace(case=SimpleNamespace(head=root, base=root, instance=SimpleNamespace(context=[])))
            with closing(create_conversation(sandbox, priced_model(), root, None)) as parent:
                parent_context = parent.get_llm_call_context()
                with closing(parent.fork(agent=parent.agent)) as branch:
                    self.assertIsNot(parent.agent.llm, branch.agent.llm)
                    self.assertEqual(parent.get_llm_call_context(), parent_context)
                    self.assertNotEqual(parent_context.prompt_cache_key, branch.get_llm_call_context().prompt_cache_key)

    def test_example_tool_ablation_omits_it_from_the_sdk(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = SimpleNamespace(case=SimpleNamespace(head=root, instance=SimpleNamespace(context=[])))
            with closing(create_conversation(sandbox, priced_model(), root, None, base_examples=False)) as conv:
                conv.send_message("Inspect this tool configuration.")
                self.assertNotIn("find_base_examples", conv.agent.tools_map)
                self.assertIn("read_source", conv.agent.tools_map)

    def test_sdk_iteration_limit_is_reported_without_replaying_the_turn(self):
        response = ModelResponse(id="mock-loop", choices=[{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function",
                "function": {"name": "read_source", "arguments": '{"path":"module.py"}'}}]}}],
            usage={"prompt_tokens": 20, "completion_tokens": 8})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "module.py").write_text("VALUE = 7")
            case = SimpleNamespace(case=SimpleNamespace(head=root, base=root, instance=SimpleNamespace(context=["module.py"])))
            with (closing(create_conversation(case, priced_model(), root, None, iterations_per_turn=1)) as conv,
                  patch("openhands.sdk.llm.llm.litellm_acompletion", return_value=response) as send):
                conv.send_message("Read the file.")
                run_turn(conv)
                save_usage(conv, priced_model(), root)
            turn, = json.loads((root / "usage.json").read_text())["sdk_turns"]
            self.assertEqual(send.call_count, 1)
            self.assertEqual(turn["execution_status"], "error")
            self.assertTrue(turn["iteration_limit_reached"])
            self.assertEqual(turn["tool_actions"], {"read_source": 1})

    def test_two_live_prs_resolve_their_own_source_and_reviewer(self):
        def open_pr(root, marker):
            root.mkdir()
            (root / "module.py").write_text(marker)
            sandbox = SimpleNamespace(case=SimpleNamespace(head=root, base=root, instance=SimpleNamespace(context=["module.py"])),
                verify=lambda source, repeats: {"behavioral_candidate": False, "observations": [
                    {"revision": "base", "status": "passed"}, {"revision": "head", "status": "passed"}]})
            reviewer = CandidateReviewer(sandbox, root, False)
            return create_conversation(sandbox, priced_model(), root, reviewer)

        with TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "left", Path(tmp) / "right"
            with closing(open_pr(left, "left")) as a, closing(open_pr(right, "right")) as b:
                for conv, root in [(a, left), (b, right)]:
                    conv.send_message("Read the current PR.")
                    tools = conv.agent.tools_map
                    result = tools["read_source"](ReadSource(path="module.py"), conv)
                    self.assertEqual(result.payload, "1: " + root.name)
                    tools["submit_test"](SubmitTest(behavior="Check the visible return value", source=root.name), conv)
                    self.assertEqual((root / "candidate-1.py").read_text(), root.name)

    def test_denied_revision_keeps_shared_draft_and_runs_sibling(self):
        response = ModelResponse(id="mock", choices=[{"message": {"role": "assistant", "content": "Done."}}],
                                 usage={"prompt_tokens": 10, "completion_tokens": 2})

        def seed(conversation, sandbox, reviewer, *, direct=False):
            conversation.send_message("Initial synthetic draft.")
            conversation.run()
            (reviewer.output / "draft.py").write_text("synthetic")
            reviewer.attempts.append({"artifact": "draft.py", "sha256": "test", "observations": [],
                                      "behavioral_candidate": False})

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = SimpleNamespace(case=SimpleNamespace(head=root, base=root, instance=SimpleNamespace(context=[])))
            with (recording(root), patch("evalium.agent.propose_draft", side_effect=seed),
                  patch("evalium.generation.model.token_counter", side_effect=[100, INPUT_LIMIT + 1, 200]),
                  patch("openhands.sdk.llm.llm.litellm_acompletion", return_value=response) as send):
                histories = generate_pair(sandbox, priced_model(), root)
            ops = status(root, timeline=True)
            calls = [r for r in ops["timeline"] if r["operation"] == "llm.call"]
            self.assertEqual([(r["arm"], r["dispatched"]) for r in calls],
                             [("draft", True), ("baseline", False), ("guided", True)])
            self.assertEqual(ops["reported_tokens"]["input_tokens"], 20)
            self.assertEqual(ops["reported_tokens"]["output_tokens"], 4)
            self.assertEqual(histories["baseline"], histories["guided"])
            self.assertEqual(histories["baseline"][0]["artifact"], "draft.py")
            blocked = json.loads((root / "baseline/usage.json").read_text())
            sibling = json.loads((root / "guided/usage.json").read_text())
            self.assertEqual(blocked["blocked_reason"], "estimated_input_limit")
            self.assertEqual(blocked["dispatch_count"], 0)
            self.assertEqual(sibling["dispatch_count"], 1)
            self.assertEqual(send.call_count, 2)

    def test_real_conversation_and_fork_meter_independent_calls(self):
        provider = priced_model()
        response = ModelResponse(id="mock", choices=[{"message": {"role": "assistant", "content": "Done."}}],
                                 usage={"prompt_tokens": 10, "completion_tokens": 2})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = SimpleNamespace(case=SimpleNamespace(head=root, base=root, instance=SimpleNamespace(context=[])))
            with (closing(create_conversation(sandbox, provider, root, CandidateReviewer(sandbox, root, False))) as draft,
                  patch("openhands.sdk.llm.llm.litellm_acompletion", return_value=response) as send,
                  patch("evalium.generation.model.token_counter", return_value=200) as count):
                draft.send_message("Finish.")
                draft.run()
                self.assertTrue(count.call_args.kwargs["tools"])
                self.assertEqual(send.call_args.kwargs["max_retries"], 0)
                self.assertEqual(send.call_args.kwargs["max_completion_tokens"], OUTPUT_LIMIT)
                self.assertEqual(draft.agent.llm._dispatches, [200])
                with closing(draft.fork()) as branch:
                    self.assertIsInstance(branch.agent.llm, BudgetedLLM)
                    self.assertEqual(branch.agent.llm._dispatches, [])
                    branch.send_message("Finish again.")
                    branch.run()
                    self.assertEqual(len(branch.agent.llm.metrics.token_usages), 1)
                    self.assertEqual(branch.agent.llm._dispatches, [200])
                self.assertEqual(draft.agent.llm._dispatches, [200])

    def test_unmeasurable_or_oversized_input_and_call_limit_stop_before_transport(self):
        for count, call_limit, reason in [(0, 1, "input_count_unavailable"),
                                           (INPUT_LIMIT + 1, 1, "estimated_input_limit"),
                                           (10, 0, "dispatch_limit")]:
            with self.subTest(reason=reason):
                llm = BudgetedLLM(model="openai/gpt-4o-mini", usage_id="test", api_key="offline")
                llm.evalium_input_cap = INPUT_LIMIT
                llm._call_limit = call_limit
                with (patch.object(LLM, "_prepare_transport_kwargs", return_value={"messages": []}),
                      patch("evalium.generation.model.token_counter", return_value=count),
                      patch("openhands.sdk.llm.llm.litellm_acompletion") as send):
                    with self.assertRaisesRegex(ValueError, reason):
                        llm._transport_call(messages=[])
                    send.assert_not_called()
                    self.assertEqual(llm._dispatches, [])

    def test_failed_dispatch_still_spends_the_call_slot(self):
        llm = BudgetedLLM(model="openai/gpt-4o-mini", usage_id="test", api_key="offline")
        llm._call_limit = 1
        with (patch.object(LLM, "_prepare_transport_kwargs", return_value={"messages": []}),
              patch("evalium.generation.model.token_counter") as count,
              patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=TimeoutError) as send):
            with self.assertRaises(TimeoutError):
                llm._transport_call(messages=[])
            with self.assertRaisesRegex(ValueError, "dispatch_limit"):
                llm._transport_call(messages=[])
            count.assert_not_called()
            self.assertEqual(llm._dispatches, [None])
            self.assertEqual(send.call_count, 1)


class UsageTests(unittest.TestCase):
    def usage(self, provider, dispatched, rows, receipts=()):
        llm = SimpleNamespace(metrics=SimpleNamespace(token_usages=rows), _dispatches=[100] * dispatched,
                              _call_limit=20, _blocked_reason=None, _responses_dispatches=list(receipts))
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            save_usage(SimpleNamespace(agent=SimpleNamespace(llm=llm, _sdk_turns=[])), provider, output)
            return json.loads((output / "usage.json").read_text())

    def test_rates_apply_to_disjoint_buckets(self):
        row = TokenUsage(prompt_tokens=100, completion_tokens=30, cache_read_tokens=60,
                         cache_write_tokens=10, reasoning_tokens=20)
        provider = priced_model(input_cache_read=0.000001, input_cache_write=0.000004)
        usage = self.usage(provider, 1, [row])
        self.assertAlmostEqual(usage["estimated_cost_usd_without_cache_discount"], 0.00044)
        self.assertAlmostEqual(usage["estimated_cost_usd_with_cache_rates"], 0.00040)
        self.assertTrue(usage["usage_complete"])
        self.assertEqual(usage["reported_token_totals"]["completion_tokens"], 30)

    def test_responses_receipt_supplies_missing_sdk_writes(self):
        sdk = TokenUsage(prompt_tokens=100, completion_tokens=30, cache_read_tokens=60)
        receipt = dict(input_tokens=100, output_tokens=30, cache_read_tokens=60, cache_write_tokens=10)
        provider = priced_model(input_cache_read=0.000001, input_cache_write=0.000004)
        usage = self.usage(provider, 1, [sdk], [receipt])
        self.assertEqual(usage["calls"][0]["cache_write_tokens"], 10)
        self.assertAlmostEqual(usage["estimated_cost_usd_with_cache_rates"], 0.00040)
        receipt.pop("cache_write_tokens")
        self.assertIsNone(self.usage(provider, 1, [sdk], [receipt])["estimated_cost_usd_with_cache_rates"])

    def test_partial_telemetry_has_no_stage_estimate(self):
        row = TokenUsage(prompt_tokens=4, completion_tokens=1)
        usage = self.usage(priced_model(), 2, [row])
        self.assertFalse(usage["usage_complete"])
        self.assertIsNone(usage["estimated_cost_usd_without_cache_discount"])
        self.assertIsNone(usage["estimated_cost_usd_with_cache_rates"])
        self.assertAlmostEqual(usage["reported_subtotal_usd_without_cache_discount"], 0.000016)
        empty = self.usage(priced_model(), 0, [])
        self.assertEqual(empty["estimated_cost_usd_without_cache_discount"], 0)

    def test_cache_breakdown_requires_known_rates_and_consistent_counts(self):
        for provider, cached in [(priced_model(), 1), (priced_model(input_cache_read=0), 11)]:
            usage = self.usage(provider, 1, [TokenUsage(prompt_tokens=10, cache_read_tokens=cached)])
            self.assertIsNone(usage["estimated_cost_usd_with_cache_rates"])
            self.assertAlmostEqual(usage["estimated_cost_usd_without_cache_discount"], 0.00002)
        invalid_units = self.usage(priced_model(unit="million_tokens"), 1, [TokenUsage(prompt_tokens=10)])
        self.assertIsNone(invalid_units["estimated_cost_usd_without_cache_discount"])

    def test_reservation_rejects_bad_rates_and_includes_cache_write_premium(self):
        for value in [-0.000001, float("nan"), float("inf"), True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                priced_model(prompt=value).reserved_cost_usd(1)
        provider = priced_model(input_cache_write="0.000004")
        self.assertAlmostEqual(provider.reserved_cost_usd(2), 2 * TURNS * ITERATIONS_PER_TURN *
                               (INPUT_LIMIT * 0.000004 + OUTPUT_LIMIT * 0.000008))
