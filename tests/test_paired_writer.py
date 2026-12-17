"""Exercise the experiment's actual tool boundary with offline model responses."""
import json
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.provider import Provider


@pytest.mark.parametrize("extra", [{}, {"summary": "Check result", "security_risk": "LOW"}, {"unknown": 1}])
def test_paired_writer_validates_through_agent(tmp_path, extra):
    script = Path(__file__).parents[1] / "experiments/writer-calibration/paired_writer.py"
    collect = run_path(str(script))["collect_revision"]
    source = "import unittest\nclass Test(unittest.TestCase):\n    def test_result(self): self.assertEqual(1, 1)\n"
    args = dict(source=source, behavior="Check the public return value.", **extra)
    call = {"id": "one", "type": "function",
            "function": {"name": "submit_test", "arguments": json.dumps(args)}}
    response = ModelResponse(id="offline", choices=[{"finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
        usage={"prompt_tokens": 60, "completion_tokens": 40})
    provider = Provider("gpt-4o-mini", SecretStr("offline"), {})
    with patch("openhands.sdk.llm.llm.litellm_acompletion", return_value=response) as send:
        if "unknown" in extra:
            with pytest.raises(ValueError, match="got 0"):
                collect(provider, tmp_path, "Submit the file.")
        else:
            assert collect(provider, tmp_path, "Submit the file.") == source.encode()
    assert send.call_count == 1
    assert [tool["function"]["name"] for tool in send.call_args.kwargs["tools"]] == ["submit_test"]
    assert json.loads((tmp_path / "usage.json").read_text())["dispatch_count"] == 1


def test_queue_releases_workers_and_retries_only_empty_timeouts(tmp_path, monkeypatch):
    from threading import Event

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "experiments/writer-calibration"))
    import paired_queue

    started = Event()
    calls = []

    def respond(provider, output, prompt):
        calls.append((prompt, provider.request_timeout_seconds))
        if prompt == "slow":
            assert started.wait(5), "Next PR blocked behind slow PR"
        if prompt == "next":
            started.set()
        if prompt == "timeout" and output.name == "retry":
            return b"recovered"
        if prompt in ("timeout", "invalid", "executed", "later"):
            turn = {"model_timeout": prompt != "invalid",
                    "tool_actions": {"submit_test": 1} if prompt == "executed" else {}}
            (output / "usage.json").write_text(json.dumps({"dispatch_count": 1, "sdk_turns": [turn]}))
            raise ValueError("no file")
        return prompt.encode()

    monkeypatch.setattr(paired_queue, "collect_revision", respond)
    provider = Provider("fixture", SecretStr("offline"), {"unit": "token", "prompt": 0, "completion": 0})
    pairs = [[(tmp_path / name, name) for name in pair] for pair in
             [("slow", "later"), ("timeout", "invalid"), ("next", "executed")]]
    pairs = [pairs[1], pairs[0], pairs[2]]
    rows = paired_queue.run_pairs(provider, pairs, workers=2, timeout=180, retry_timeout=240)
    recovered = rows[0][0]
    assert recovered["primary"]["status"] == "timeout"
    assert recovered["recovery"]["status"] == "delivered"
    assert recovered["primary"]["prompt_sha256"] == recovered["recovery"]["prompt_sha256"]
    assert rows[1][1]["recovery"]["status"] == "budget_exhausted"
    assert [name for name, deadline in calls if deadline == 240] == ["timeout"]
    assert len(calls) == 7
    assert calls.index(("invalid", 180)) < calls.index(("timeout", 240))
    assert (tmp_path / "timeout/retry/result.json").exists()
    assert (tmp_path / "timeout/result.json").exists()
