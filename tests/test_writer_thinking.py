"""No paid requests: exercise writer policy through the real SDK chat boundary."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from litellm import ModelResponse
from pydantic import SecretStr

from evalium.generation.model import save_model_usage
from evalium.generation.runtime import create_model
from evalium.provider import GO, Provider


class WriterThinkingTests(unittest.TestCase):
    def setUp(self):
        self.provider = Provider("opencode-go/deepseek-v4.1-flash", SecretStr("fixture"), {},
                                 GO + "/openai/v1", writer_thinking="disabled")

    def test_effective_writer_request_and_actual_response_ledger(self):
        def tool(name):
            return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}

        for policy in ("default", "disabled"):
            provider = replace(self.provider, writer_thinking=policy)
            llm = create_model(provider)
            replies = [
                ModelResponse(choices=[{"finish_reason": "length", "message": {
                    "role": "assistant", "content": None, "reasoning_content": "private"}}],
                    usage={"prompt_tokens": 42, "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 30}}),
                ModelResponse(choices=[{"finish_reason": "tool_calls", "message": {
                    "role": "assistant", "tool_calls": [{"id": "1", "type": "function",
                                                         "function": {"name": "record_probe", "arguments": "{}"}}]}}]),
            ]
            with patch("openhands.sdk.llm.llm.litellm_completion", side_effect=replies) as send:
                for name in ("submit_test", "record_probe"):
                    llm._transport_call(messages=[{"role": "user", "content": "x"}], tools=[tool(name)])
            writer, reviewer = [c.kwargs for c in send.call_args_list]
            expected = {"type": "disabled"} if policy == "disabled" else None
            self.assertEqual(writer.get("extra_body", {}).get("thinking"), expected)
            self.assertEqual(reviewer["extra_body"]["thinking"], {"type": "disabled"})
            with TemporaryDirectory() as folder:
                output = Path(folder)
                save_model_usage(llm, provider, output, [])
                raw = (output / "usage.json").read_text()
            self.assertNotIn("private", raw)
            report = json.loads(raw)
            draft, judge = report["chat_dispatches"]
            self.assertEqual(report["writer_thinking"], policy)
            self.assertEqual((draft["purpose"], draft["thinking"], draft["finish_reason"]), ("writer", policy, "length"))
            self.assertEqual((draft["returned_tools"], draft["reasoning_tokens"], draft["completion_tokens"]), ([], 30, 30))
            self.assertEqual((judge["purpose"], judge["thinking"], judge["returned_tools"]),
                             ("reviewer", "disabled", ["record_probe"]))
            self.assertIsNone(judge["completion_tokens"])

    def test_thinking_level_defaults_and_conflicts(self):
        from evalium.experiment import WriterSettings

        defaults = WriterSettings()
        self.assertEqual((defaults.writer_thinking, defaults.thinking_level), ("default", None))
        self.assertEqual((defaults.input_cap, defaults.output_cap), ("catalog", "catalog"))
        with self.assertRaisesRegex(ValueError, "thinking_level"):
            WriterSettings(writer_thinking="disabled", thinking_level="high")
        # Direct provider construction: disabled + level is a thinking conflict.
        with self.assertRaisesRegex(ValueError, "thinking"):
            replace(self.provider, thinking_level="high")
        # A level alone becomes the reasoning effort.
        leveled = replace(self.provider, writer_thinking="default", thinking_level="high")
        self.assertEqual((leveled.effort, leveled.thinking_level), ("high", "high"))
        self.assertEqual(leveled.runtime_settings()["thinking_level"], "high")

    def test_pinned_thinking_level_validated_against_catalog(self):
        item = {"id": self.provider.wire_model, "limit": {"input": 20000, "output": 10000},
                "recommended_api": "chat-completions",
                "capabilities": {"reasoning": {"effort": ["low"]}}}
        payload = json.dumps({"data": [item]}).encode()
        pinned = {"writer_thinking": "default", "thinking_level": "high",
                  "input_cap": "catalog", "output_cap": "catalog"}
        with (patch("evalium.provider.build_opener") as opener,
              patch.dict("os.environ", {"OPENCODE_API_KEY": "fixture"}),
              patch("evalium.provider.dotenv_values", return_value={})):
            opener.return_value.open.side_effect = lambda *args, **kwargs: BytesIO(payload)
            with self.assertRaisesRegex(ValueError, "Unsupported thinking_level"):
                Provider.load(self.provider.model, None, writer_settings=pinned)
            pinned["thinking_level"] = "low"
            actual = Provider.load(self.provider.model, None, writer_settings=pinned)
            self.assertEqual((actual.thinking_level, actual.effort), ("low", "low"))

    def test_unsupported_provider_or_effort_fails_before_dispatch(self):
        for overrides in ({"model": "opencode-go/hy4-flash"}, {"api_mode": "responses"},
                          {"endpoint": "https://example.invalid"}, {"effort": "high"}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "thinking"):
                replace(self.provider, **overrides)

    def test_pinned_catalog_and_numeric_settings_override_bad_ambient_values(self):
        item = {"id": self.provider.wire_model, "limit": {"input": 20000, "output": 10000},
                "recommended_api": "chat-completions"}
        payload = json.dumps({"data": [item]}).encode()
        pinned = {"writer_thinking": "disabled", "input_cap": "catalog", "output_cap": 4096}
        with (patch("evalium.provider.build_opener") as opener,
              patch.dict("os.environ", {"OPENCODE_API_KEY": "fixture", "EVALIUM_REASONING_BY_MODEL": "invalid-json",
                                        "EVALIUM_MAX_OUTPUT_TOKENS": "invalid"}),
              patch("evalium.provider.dotenv_values", return_value={})):
            opener.return_value.open.side_effect = lambda *args, **kwargs: BytesIO(payload)
            actual = Provider.load(self.provider.model, None, writer_settings=pinned)
            self.assertEqual((actual.input_cap, actual.catalog_input, actual.output_cap), (None, 20000, 4096))
            self.assertEqual(actual.runtime_settings()["writer_thinking"], "disabled")
            for bad in (True, 0, 10001):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "pinned output_cap"):
                    Provider.load(self.provider.model, None, writer_settings={**pinned, "output_cap": bad})
