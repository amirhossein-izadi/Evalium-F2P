"""Exercise actual SDK history reduction and transport; stub only model responses."""
import asyncio
from contextlib import closing
import json
from types import SimpleNamespace
from unittest.mock import patch

from litellm import ModelResponse
from litellm.types.llms.openai import InputTokensDetails
from openhands.sdk.llm.exceptions import LLMTimeoutError
from openhands.sdk import Message
from openhands.sdk.context.view import View
from openhands.sdk.event.condenser import Condensation
from openhands.sdk.event.llm_convertible import MessageEvent
from pydantic import SecretStr
import pytest

from evalium.agent import CandidateReviewer, create_conversation, save_usage
from evalium.generation.compaction import StageCondenser
from evalium.generation.runtime import create_model
from evalium.generation.usage import record_response_usage
from evalium.leakage.handoff import _verify_repair_catalog
from evalium.observability.journal import recording, span, status
from evalium.provider import Provider


def test_catalog_window_and_per_model_reasoning(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "offline")
    monkeypatch.setenv("EVALIUM_MAX_INPUT_TOKENS", "32768")
    monkeypatch.setenv("EVALIUM_MAX_OUTPUT_TOKENS", "8192")
    monkeypatch.delenv("EVALIUM_REPLAY_TOKEN_CAPS", raising=False)
    monkeypatch.setenv("EVALIUM_REASONING_BY_MODEL", '{"opencode-go/a":"xhigh","opencode-go/b":"xmax"}')
    items = [dict(id=name, recommended_api="chat-completions",
                  limit=dict(context=100000, input=120000, output=64000),
                  capabilities={"reasoning": {"effort": ["xhigh", "xmax"]}}) for name in "ab"]
    with patch("evalium.provider._catalog_rows", return_value=items):
        for name, effort in zip("ab", ("xhigh", "xmax")):
            p = Provider.load("opencode-go/" + name, None)
            assert p.input_cap is p.output_cap is None
            assert p.effort == effort and p.catalog_input == 100000
            assert create_model(p).compact_at_tokens == 85000
        p = Provider.load("opencode-go/b", None, writer_settings={"compact_at_percent": 75})
        assert p.effort is None and create_model(p).compact_at_tokens == 75000
        with pytest.raises(ValueError, match="Unsupported reasoning"):
            Provider.load("opencode-go/a", None, writer_settings={"effort": "high"})
        monkeypatch.setenv("EVALIUM_REPLAY_TOKEN_CAPS", "1")
        historical = Provider.load("opencode-go/a", None)
        assert (historical.input_cap, historical.output_cap) == (32768, 8192)
        pinned = Provider.load("opencode-go/a", None, writer_settings={"effort": "default"})
        assert pinned.input_cap is pinned.output_cap is None


def reply(text):
    return ModelResponse(id="test", choices=[{"message": {"role": "assistant", "content": text}}],
                         usage={"prompt_tokens": 500, "completion_tokens": 22,
                                "prompt_tokens_details": {"cached_tokens": 200},
                                "completion_tokens_details": {"reasoning_tokens": 10}})


def test_real_summary_uses_fork_slot_and_preserves_task(tmp_path):
    provider = Provider("gpt-4o-mini", SecretStr("offline"), {}, catalog_input=20000)
    sandbox = SimpleNamespace(case=SimpleNamespace(head=tmp_path, base=tmp_path,
                                                  instance=SimpleNamespace(context=[])))
    reviewer = CandidateReviewer(sandbox, tmp_path, False)
    events = [MessageEvent(llm_message=Message(role="assistant" if i % 2 else "user", content=text),
                           source="agent" if i % 2 else "user")
              for i, text in enumerate(["original task", "initial plan"] + [" example" * 2200] * 9
                                       + ["latest result", "continue"])]
    view = View.from_events(events)
    with (closing(create_conversation(sandbox, provider, tmp_path, reviewer)) as parent,
          closing(parent.fork()) as branch,
          patch("openhands.sdk.llm.llm.litellm_acompletion", return_value=reply("summary facts")) as send):
        llm = branch.agent.llm
        llm._call_limit = 2
        llm._submit_only = True
        assert isinstance(branch.agent.condenser, StageCondenser)
        assert branch.agent.condenser.condense(View.from_events(events[:4]), llm).events == events[:4]
        send.assert_not_called()
        result = branch.agent.condenser.condense(view, llm)
        assert isinstance(result, Condensation)
        compacted = result.apply(view.events)
        assert len(compacted) < len(events)
        assert compacted[:2] == events[:2] and compacted[-1] == events[-1]
        assert result.summary == "summary facts"
        assert not send.call_args.kwargs.get("tools")
        assert "max_completion_tokens" not in send.call_args.kwargs
        assert len(llm._dispatches) == 1 and not parent.agent.llm._dispatches
        assert branch.agent.condenser.condense(view, llm) is view
        assert send.call_count == 1
        save_usage(branch, provider, tmp_path)
        ledger = json.loads((tmp_path / "usage.json").read_bytes())
        assert ledger["usage_complete"] and ledger["dispatch_count"] == 1
        assert ledger["usage_profile"]["summary_calls"] == 1
        assert ledger["usage_profile"]["cache_read_fraction"] == 0.4
        assert ledger["usage_profile"]["reported_cost_usd"] is None
        assert ledger["usage_profile"]["cache_breakdown_complete"] is False
        assert ledger["reported_token_totals"]["completion_tokens"] == 22
        writer = {"stable_tools": True, "tools_sha256": "writer"}
        data = {"chat_dispatches": [writer, *ledger["chat_dispatches"], writer], "dispatch_count": 3}
        _verify_repair_catalog(data, [result.model_dump(mode="json")], 1)
        with pytest.raises(ValueError, match="Unverified compaction"):
            _verify_repair_catalog(data, [], 1)


def test_monitor_separates_reported_cost_from_rates_and_missing_calls(tmp_path):
    with recording(tmp_path):
        with span("llm.call", model="a", dispatched=True, purpose="compaction") as fields:
            usage = SimpleNamespace(input_tokens=100, output_tokens=30, cost=0.002,
                                    input_tokens_details=SimpleNamespace(cached_tokens=70),
                                    output_tokens_details=SimpleNamespace(reasoning_tokens=20))
            record_response_usage(fields, SimpleNamespace(usage=usage), 0.001, 0.001)
        with span("llm.call", model="b", dispatched=True):
            pass
    report = status(tmp_path)
    assert report["costs"]["llm_reported_usd"] == 0.002
    assert report["costs"]["llm_estimated_usd"] == pytest.approx(0.13)
    assert report["llm_calls"]["compaction"] == report["llm_calls"]["without_reported_cost"] == 1
    assert report["model_usage"]["b"] == {"dispatches": 1}
    assert report["model_usage"]["a"]["output_tokens"] == 30
    assert report["model_usage"]["a"]["cache_read_tokens"] == 70
    assert report["llm_calls"]["without_estimated_cost"] == 1
    assert report["model_usage"]["a"]["estimated_cost_calls"] == 1


def test_omitted_cache_read_is_not_a_measured_zero():
    for details, expected in [(InputTokensDetails(), None), (InputTokensDetails(cached_tokens=0), 0)]:
        fields = {}
        usage = SimpleNamespace(input_tokens=8, output_tokens=5, input_tokens_details=details)
        record_response_usage(fields, SimpleNamespace(usage=usage))
        assert fields.get("cache_read_tokens") == expected


@pytest.mark.parametrize("mode", ["chat", "responses"])
def test_summary_deadline_preserves_transport_error_and_audit(mode):
    async def stalled(**kwargs):
        await asyncio.sleep(10)
        pytest.fail("transport deadline did not cancel request")

    llm = create_model(Provider("gpt-4o-mini", SecretStr("offline"), {}, api_mode=mode,
                                request_timeout_seconds=1))
    llm._call_limit = 2
    events = [MessageEvent(source="user", llm_message=Message(role="user", content=str(i))) for i in range(16)]
    view = View(events=events, unhandled_condensation_request=True)
    target = "litellm_acompletion" if mode == "chat" else "litellm_aresponses"
    with patch("openhands.sdk.llm.llm." + target, side_effect=stalled) as send, pytest.raises(LLMTimeoutError):
        StageCondenser().condense(view, llm)
    assert send.call_count == len(llm._dispatches) == 1
    row, = llm._chat_dispatches or llm._responses_dispatches
    assert row["summary_status"] == "failed" and "condensation_id" not in row
    writer = {"stable_tools": True, "tools_sha256": "writer"}
    _verify_repair_catalog({"chat_dispatches": [writer, row, writer], "dispatch_count": 3}, [], 1)


def test_negative_output_cannot_reduce_reservation():
    with pytest.raises(ValueError, match="catalog_output"):
        Provider("bad", SecretStr("offline"), {}, catalog_input=100, catalog_output=-1)


def test_empty_automatic_summary_keeps_history_and_charges_slot():
    model = create_model(Provider("gpt-4o-mini", SecretStr("offline"), {}, catalog_input=20000))
    view = View.from_events([MessageEvent(source="user", llm_message=Message(role="user", content=" example"*2200))
                             for _ in range(12)])
    with patch("openhands.sdk.llm.llm.litellm_acompletion", return_value=reply("  ")):
        assert asyncio.run(StageCondenser().acondense(view, model)) is view
    assert len(model._dispatches) == 1
    assert model._chat_dispatches[0]["summary_status"] == "failed"
