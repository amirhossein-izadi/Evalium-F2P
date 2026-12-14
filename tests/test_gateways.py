import unittest
from unittest.mock import patch

from openhands.sdk import LLM
from pydantic import SecretStr

from evalium.auxiliary import embed
from evalium.generation.model import DispatchLimitError
from evalium.generation.runtime import create_model
from evalium.provider import GO, Provider, go_rates


class GatewayTests(unittest.TestCase):
    def test_read_only_model_catalog_retries_transient_errors_only(self):
        from io import BytesIO
        from unittest.mock import Mock
        from urllib.error import HTTPError
        from urllib.request import Request

        from evalium.provider import _catalog_rows

        url = "https://example.invalid/models"
        request = Request(url)
        for code in (503, 403):
            with self.subTest(code=code):
                opener = Mock()
                opener.open.side_effect = [HTTPError(url, code, "offline", None, None), BytesIO(b'{"data": []}')]
                with patch("evalium.provider.build_opener", return_value=opener), patch("evalium.provider.sleep"):
                    if code == 503:
                        self.assertEqual(_catalog_rows(request), [])
                        self.assertEqual(opener.open.call_count, 2)
                    else:
                        with self.assertRaises(HTTPError):
                            _catalog_rows(request)
                        opener.open.assert_called_once()

    def test_malformed_reasoning_config_fails_before_catalog_access(self):
        for value in ('{"model":', '{"model": 1}'):
            with self.subTest(value=value), patch.dict("os.environ", {"EVALIUM_REASONING_BY_MODEL": value}), \
                 patch("evalium.provider.credential", return_value="offline"), patch("evalium.provider._catalog_rows") as load:
                with self.assertRaisesRegex(ValueError, "EVALIUM_REASONING_BY_MODEL.*JSON object"):
                    Provider.load("opencode-go/deepseek-v4.1-flash", None)
                load.assert_not_called()

    def test_responses_metering_and_conversation_identity(self):
        provider = Provider(
            "opencode-go/muse-ember-1.1-free",
            SecretStr("offline"),
            {},
            GO + "/openai/v1",
            "responses",
        )
        model = create_model(provider)
        self.assertEqual(model.model, "openai/muse-ember-1.1-free")
        self.assertEqual(model.api_mode, "responses")
        model._call_limit = 2
        model._submit_only = True
        request = {
            "tools": [{"name": "submit_test"}, {"name": "read_source"}],
            "input": [],
        }
        with patch.object(
            LLM, "_build_responses_call_kwargs", side_effect=lambda: dict(request)
        ):
            first = model._build_responses_call_kwargs()
            second = model._build_responses_call_kwargs()
            with self.assertRaises(DispatchLimitError):
                model._build_responses_call_kwargs()
        self.assertEqual(first["tools"], [{"name": "submit_test"}])
        self.assertEqual([row["dispatch"] for row in model._responses_dispatches], [1, 2])
        self.assertEqual(model._responses_dispatches[0]["tools_sha256"], model._catalog_record(first)["tools_sha256"])
        self.assertNotEqual(model._responses_dispatches[0]["tools_sha256"], model._catalog_record(request)["tools_sha256"])
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual(first["extra_headers"], second["extra_headers"])
        self.assertNotEqual(create_model(provider)._go_session_id, model._go_session_id)

    def test_responses_catalog_hash_spans_plan_and_write_but_not_repair(self):
        provider = Provider("opencode-go/muse-ember-1.1-free", SecretStr("offline"), {},
                            GO + "/openai/v1", "responses")
        model = create_model(provider)
        tools = [{"name": name} for name in ("read_source", "ready_to_write_test", "submit_test")]
        with patch.object(LLM, "_build_responses_call_kwargs", side_effect=lambda: {"input": [], "tools": tools}):
            model._stable_tools = True
            model._build_responses_call_kwargs()
            model._submit_only = True
            model._build_responses_call_kwargs()
            model._stable_tools = False
            model._build_responses_call_kwargs()
        first, writing, repair = model._responses_dispatches
        self.assertEqual(first["tools_sha256"], writing["tools_sha256"])
        self.assertNotEqual(first["tools_sha256"], repair["tools_sha256"])
        self.assertTrue(writing["stable_tools"])
        self.assertFalse(repair["stable_tools"])
        self.assertFalse(model._chat_dispatches)

    def test_uncapped_transports_remove_sdk_limits_and_forward_reasoning(self):
        provider = Provider("opencode-go/muse-ember-1.1-free", SecretStr("offline"), {},
                            GO + "/openai/v1", "responses", input_cap=None, output_cap=None, effort="low")
        llm = create_model(provider)
        with patch.object(LLM, "_build_responses_call_kwargs", return_value={"input": [], "max_output_tokens": 1800}), \
             patch("evalium.generation.model.token_counter", return_value=100_000):
            request = llm._build_responses_call_kwargs()
            self.assertNotIn("max_output_tokens", request)
            self.assertEqual(request["reasoning"], {"effort": "low"})
        with patch.object(LLM, "_prepare_transport_kwargs", return_value={"messages": [], "max_tokens": 12,
                                                                         "max_completion_tokens": 1800}):
            request = llm._prepare_transport_kwargs()
            self.assertFalse({"max_tokens", "max_completion_tokens"} & request.keys())
            self.assertEqual(request["reasoning_effort"], "low")

    def test_deepseek_review_and_writer_follow_configured_effort(self):
        provider = Provider("opencode-go/deepseek-v4.1-flash", SecretStr("fixture"), {},
                            GO + "/openai/v1", effort="low")
        llm = create_model(provider)
        for name in ("record_review", "record_probe", "record_contract", "submit_test"):
            request = {"messages": [], "tools": [{"function": {"name": name}}],
                       "extra_body": {"fixture": True}}
            with patch.object(LLM, "_prepare_transport_kwargs", return_value=request):
                actual = llm._prepare_transport_kwargs()
            self.assertTrue(actual["extra_body"]["fixture"])
            self.assertEqual(actual["reasoning_effort"], "low")
            self.assertNotIn("thinking", actual["extra_body"])

    def test_free_catalog_rate_and_peak_reservation(self):
        prices = {
            "text": {
                "input": {"price": 0, "cache": {"read": 0}},
                "output": {"price": 0},
            },
            "multipliers": [{"factor": 2}],
        }
        provider = Provider("free", SecretStr("test"), go_rates({"cost": prices}))
        self.assertEqual(provider.reserved_cost_usd(1), 0)
        prices["text"]["input"]["price"] = 1
        priced = Provider("paid", SecretStr("test"), go_rates({"cost": prices}))
        self.assertEqual(priced.token_rate("prompt"), 1e-6)
        self.assertEqual(priced.pricing["reservation_multiplier"], 2)

    def test_embedding_rows_follow_input_order(self):
        data = {
            "model": "fixture",
            "data": [
                {"index": 1, "embedding": [2.0]},
                {"index": 0, "embedding": [1.0]},
            ],
        }
        with patch("evalium.auxiliary._post", return_value=data):
            self.assertEqual(embed(["a", "b"])["vectors"], [[1.0], [2.0]])
            with self.assertRaises(ValueError):
                embed(["a"])
