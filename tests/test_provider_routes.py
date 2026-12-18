"""Exercise OpenHands and LiteLLM through HTTP serialization without paid calls."""
from io import BytesIO
import json
from unittest.mock import patch

import httpx
from openhands.sdk import Message
import pytest

from evalium.generation.behavior_judge import RecordReviewTool
from evalium.generation.runtime import create_model
from evalium.generation.tools.submission import SubmitTestTool
from evalium.provider import Provider


@pytest.mark.parametrize(("levels", "expected"), [
    (["low", "none", "minimal"], "minimal"), (["none"], None), (["none", "low"], "low"),
    (["max", "high", "low"], "low"), (["high"], None), (None, None), ("low", None),
])
def test_lowest_supported_requires_verified_effort_and_reaches_wire(monkeypatch, levels, expected):
    monkeypatch.setenv("OPENCODE_API_KEY", "fixture")
    item = {"id": "test-provider", "recommended_api": "responses",
            "limit": {"context": 65536, "output": 16384},
            "capabilities": {"reasoning": {"effort": levels, "default": {"value": "high"}}},
            "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}}
    settings = dict(input_cap="catalog", output_cap="catalog", effort="lowest_supported")
    with patch("evalium.provider._catalog_rows", return_value=[item]):
        if expected is None:
            with pytest.raises(ValueError, match="No verified"):
                Provider.load("opencode-go/test-provider", None, writer_settings=settings)
            return
        provider = Provider.load("opencode-go/test-provider", None, writer_settings=settings)
    assert provider.runtime_settings()["reasoning_effort"] == expected
    observed = []

    async def send(client, request, **kwargs):
        observed.append(json.loads(request.content))
        reply = {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
                 "model": "test-provider", "output": [{"id": "r1", "type": "reasoning",
                 "encrypted_content": "opaque", "summary": []}, {"id": "msg_1", "type": "message",
                 "role": "assistant", "status": "completed", "content": [
                     {"type": "output_text", "text": "ok", "annotations": []}]}],
                 "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150,
                           "input_tokens_details": {"cached_tokens": 0},
                           "output_tokens_details": {"reasoning_tokens": 40}}}
        return httpx.Response(200, json=reply, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    llm = create_model(provider)
    prompt = Message(role="user", content="request")
    with patch("evalium.generation.model.token_counter") as count:
        result = llm.generate(messages=[prompt])
        llm.generate(messages=[prompt, result.message, Message(role="user", content="continue")])
        count.assert_not_called()
    assert len(observed) == 2
    for body in observed:
        assert body["reasoning"]["effort"] == expected
        assert "max_output_tokens" not in body
    assert any(i.get("encrypted_content") == "opaque" for i in observed[1]["input"])
    assert llm._dispatches == [None, None]
    assert [(u.prompt_tokens, u.completion_tokens, u.reasoning_tokens)
            for u in llm.metrics.token_usages] == [(100, 50, 40)] * 2


@pytest.mark.parametrize(("model", "path", "key", "effort"), [
    ("direct/openai/gpt-5-mini", "https://api.openai.com/v1/responses", "OPENAI_API_KEY", "low"),
    ("direct/anthropic/claude-sonnet-4-6", "https://api.anthropic.com/v1/messages", "ANTHROPIC_API_KEY", "high"),
    ("openrouter/anthropic/claude-sonnet-4.6", "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "medium"),
    ("opencode-go/deepseek-v4.1-flash", "https://opencode.ai/inference/go/openai/v1/chat/completions", "OPENCODE_API_KEY", "off"),
    ("openai/gpt-4o-mini", "https://api.hormouz.net/v1/chat/completions", "HORMOUS_API_KEY", None),
])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_writer_wire(model, path, key, effort, override, final, native, monkeypatch):
    effort = effort if override else None
    monkeypatch.setenv(key, "test-credential")
    observed = []

    async def send(client, request, **kwargs):
        assert str(request.url) == path
        observed.append((request.headers, json.loads(request.content)))
        if path.endswith("/responses"):
            reply = {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
                     "model": "gpt-5-mini", "output": [{"id": "msg_1", "type": "message", "status": "completed",
                     "role": "assistant", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}]}
        elif path.endswith("/messages"):
            reply = {"id": "msg_1", "type": "message", "model": "claude-sonnet-4-6", "role": "assistant",
                     "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                     "usage": {"input_tokens": 8, "output_tokens": 1}}
        else:
            reply = {"id": "chatcmpl-test", "model": "test", "object": "chat.completion", "created": 1,
                     "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
        return httpx.Response(200, json=reply, request=request)

    catalog = {"data": [{"id": model.removeprefix("opencode-go/").removeprefix("openrouter/"),
                          "recommended_api": "chat-completions", "supported_parameters": ["reasoning"]}]}
    with patch("evalium.provider.build_opener") as opener:
        opener.return_value.open.return_value = BytesIO(json.dumps(catalog).encode())
        provider = Provider.load(model, None, writer_settings={"input_cap": "catalog", "output_cap": "catalog",
                                                              "effort": effort or "default"})
    llm = create_model(provider)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    llm.evalium_native_single_call = native
    llm._submit_only = not final
    llm._final_submission = final
    llm._call_limit = 1
    llm.generate(messages=[Message(role="user", content="Hello")],
                 tools=SubmitTestTool.create(None) + RecordReviewTool.create(None))
    assert llm._submission_dispatch == (1 if final else None)
    assert len(observed) == 1
    headers, body = observed[0]
    if native:
        if path.endswith("/messages"):
            assert body["tool_choice"]["disable_parallel_tool_use"] is True
        else:
            assert body["parallel_tool_calls"] is False
    else:
        assert "parallel_tool_calls" not in body
    assert body["model"] == provider.wire_model
    assert len(body["tools"]) == 1
    tool = body["tools"][0]
    assert tool.get("function", tool)["name"] == "submit_test"
    if path.endswith("/messages"):
        assert headers["x-api-key"] == "test-credential"
        assert body["max_tokens"] == provider.catalog_output  # required by the native Messages API
    else:
        assert headers["authorization"] == "Bearer test-credential"
        assert not {"max_completion_tokens", "max_tokens", "max_output_tokens"} & body.keys()
    if model.startswith("opencode-go/"):
        assert "x-opencode-session" in headers
    else:
        assert "x-opencode-session" not in headers
    if not effort:
        assert not {"reasoning", "thinking", "reasoning_effort", "output_config"} & body.keys()
    elif model.startswith("direct/anthropic/"):
        assert body["thinking"]["type"] == "adaptive"
        assert body["output_config"]["effort"] == effort
    elif model.startswith("opencode-go/"):
        assert body["thinking"] == {"type": "disabled"}
    else:
        assert body["reasoning"]["effort"] == effort
        if model.startswith("openrouter/"):
            assert body["provider"]["require_parameters"]


def test_larger_matched_allowance_reserves_the_same_number_of_calls_as_the_study(tmp_path):
    from pathlib import Path
    from unittest.mock import Mock

    from evalium.experiment import run_experiment

    plan = Path(__file__).resolve().parents[1] / "experiments/writer-calibration/sympy.toml"
    manifest = tmp_path / "experiment.toml"
    manifest.write_text("calls_per_stage = 32\n" + plan.read_text().replace(
        "../reviewer-calibration/", str(plan.parent.parent / "reviewer-calibration") + "/"))
    provider = Mock()
    provider.runtime_settings.return_value = {}
    provider.reserved_dispatch_cost_usd.return_value = 1
    with (patch("evalium.provider.Provider.load", return_value=provider),
          patch("evalium.verified.load_public", return_value=[{"instance_id": "sympy__sympy-24661"}]),
          patch("evalium.verified.evaluate_instance") as generate,
          pytest.raises(ValueError, match="reservation requires")):
        run_experiment(manifest, tmp_path / "out", tmp_path, None, False)
    provider.reserved_dispatch_cost_usd.assert_called_once_with(128)
    generate.assert_not_called()


def test_django_development_limits_reach_transport_and_fit_reservation(monkeypatch):
    from pathlib import Path

    from evalium.experiment import load_experiment

    manifest = Path(__file__).resolve().parents[1] / "experiments/coverage-pilot/django-roomy.toml"
    plan, _, _ = load_experiment(manifest)
    model, = plan.models
    item = {"id": "deepseek-v4.1-flash", "recommended_api": "chat-completions",
            "limit": {"context": 1_000_000, "output": 384_000},
            "cost": {"text": {"input": {"price": 0.15}, "output": {"price": 0.6}},
                     "multipliers": [{"factor": 2}]}}
    monkeypatch.setenv("OPENCODE_API_KEY", "fixture")
    with patch("evalium.provider.build_opener") as opener:
        opener.return_value.open.return_value = BytesIO(json.dumps({"data": [item]}).encode())
        provider = Provider.load(model.model, None, writer_settings=model.writer_settings.model_dump(exclude_none=True))
    assert provider.runtime_settings()["request_timeout_seconds"] == 300
    llm = create_model(provider)
    request = llm._prepare_transport_kwargs(messages=[{"role": "user", "content": "test"}], enable_streaming=False)
    assert (llm.evalium_input_cap, request["max_completion_tokens"], request["timeout"]) == (98_304, 16_384, 300)
    assert "thinking" not in request.get("extra_body", {}) and "reasoning_effort" not in request
    assert plan.calls_per_stage == 12 and not plan.judge and plan.contrast == "off"
    assert provider.reserved_dispatch_cost_usd(3 * plan.calls_per_stage) == pytest.approx(1.769472)
    assert model.budget_usd == 2.0


@pytest.mark.parametrize("route,api", [("chat-completions", "chat"), ("responses", "responses")])
@pytest.mark.parametrize("mode", ["direct", "last", "disabled"])
def test_optional_named_tool_override_reaches_serialized_request(monkeypatch, route, api, mode):
    monkeypatch.setenv("OPENCODE_API_KEY", "fixture")
    settings = {"input_cap": "catalog", "output_cap": "catalog", "single_tool_choice": "auto"}
    catalog = {"data": [{"id": "test-provider", "recommended_api": route}]}
    with patch("evalium.provider.build_opener") as opener:
        opener.return_value.open.return_value = BytesIO(json.dumps(catalog).encode())
        provider = Provider.load("opencode-go/test-provider", None, writer_settings=settings)
    assert provider.runtime_settings()["single_tool_choice"] == "auto"
    assert provider.api_mode == api
    llm = create_model(provider)
    captured = []

    async def send(client, request, **kwargs):
        captured.append(json.loads(request.content))
        if api == "responses":
            reply = {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
                     "model": "test-provider", "output": [{"id": "msg_1", "type": "message",
                     "status": "completed", "role": "assistant", "content": [
                         {"type": "output_text", "text": "ok", "annotations": []}]}]}
        else:
            reply = {"id": "chatcmpl-test", "model": "test-provider", "object": "chat.completion", "created": 1,
                     "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
        return httpx.Response(200, json=reply, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    llm._submit_only = mode == "direct"
    llm._final_submission = mode == "last"
    llm._call_limit = 1 if mode == "direct" else 2
    tools = SubmitTestTool.create(None) + RecordReviewTool.create(None)

    def dispatch():
        llm.generate(messages=[Message(role="user", content="submit")], tools=tools)

    if mode != "direct":
        dispatch()
        assert len(captured[0]["tools"]) == 2
        assert llm._submission_dispatch is None
    assert not llm._last_writer_call({"tools": [{"name": "record_review"}]})
    dispatch()
    body = captured[-1]
    if mode == "disabled":
        assert len(body["tools"]) == 2
    else:
        tool, = body["tools"]
        assert tool.get("function", tool)["name"] == "submit_test"
        assert body["tool_choice"] == "auto"
    assert llm._submission_dispatch == (2 if mode == "last" else None)
    assert len(llm._dispatches) == len(captured) == llm._call_limit


@pytest.mark.parametrize("empty", [False, True])
def test_metered_responses_replay_binds_opaque_items_to_receipts(monkeypatch, empty):
    from pydantic import SecretStr
    from evalium.generation.model import DispatchLimitError
    from evalium.provider import GO

    llm = create_model(Provider("opencode-go/test", SecretStr("offline"),
                       {"unit": "token", "prompt": 0.001, "completion": 0.001},
                       GO + "/openai/v1", "responses", input_cap=32768, output_cap=200))
    observed = []
    encrypted = "opaque" * 50000

    async def send(client, request, **kwargs):
        observed.append(json.loads(request.content))
        status = "incomplete" if empty else "completed"
        response = dict(id="resp_1", object="response", created_at=1, status=status, model="test",
                        output=[dict(type="reasoning", status=status, id="r1", summary=[],
                                     encrypted_content=encrypted)],
                        usage=dict(input_tokens=40, output_tokens=200, total_tokens=240,
                                   output_tokens_details=dict(reasoning_tokens=200 if empty else 150)))
        if empty:
            response["incomplete_details"] = {"reason": "max_output_tokens"}
        else:
            response["output"].append(dict(type="function_call", id="fc1", call_id="c1",
                                           name="read", arguments="{}", status=status))
        return httpx.Response(200, json=response, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    prompt = Message(role="user", content="request")
    old = llm.generate(messages=[prompt]).message
    messages = [prompt, old]
    if not empty:
        messages.append(Message(role="tool", tool_call_id="c1", content="source"))
    messages.append(Message(role="user", content="continue"))
    llm.generate(messages=messages)
    assert len(observed) == len(llm._dispatches) == 2
    assert old.responses_reasoning_item.encrypted_content == encrypted
    assert llm._responses_dispatches[0]["output_tokens"] == 200
    assert encrypted not in repr(llm._responses_dispatches)
    row = llm._responses_dispatches[1]
    assert row["empty_reasoning_omitted"] == int(empty)
    assert row["replayed_output_reserve"] == (0 if empty else 200)
    if empty:
        assert all(i["type"] != "reasoning" for i in observed[1]["input"])
    else:
        assert [i["type"] for i in observed[1]["input"]] == [
            "message", "reasoning", "function_call", "function_call_output", "message"]
        assert observed[1]["input"][1]["encrypted_content"] == encrypted
    old.responses_reasoning_item.encrypted_content += "changed"
    with pytest.raises(DispatchLimitError, match="estimated_input_limit"):
        llm.generate(messages=messages)
    assert len(observed) == len(llm._dispatches) == 2
