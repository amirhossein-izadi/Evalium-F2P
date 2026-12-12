import os
import subprocess
import sys
from pathlib import Path

from evalium.observability.journal import recording, span, status


def test_hard_exit_retains_only_completed_provider_measurements(tmp_path):
    program = """
import os, sys
from pathlib import Path
from types import SimpleNamespace as Obj
from evalium.generation.usage import record_response_usage
from evalium.observability.journal import recording, span, update_active

with recording(Path(sys.argv[1])), span("llm.call", instance="demo") as fields:
    fields.update(dispatched=True, estimated_input_tokens=900)
    update_active(**fields)
    fields["private_payload"] = "SECRET"
    record_response_usage(fields, Obj(usage=Obj(prompt_tokens=100, completion_tokens=9,
        prompt_tokens_details=Obj(cached_tokens=40, cache_write_tokens=10),
        completion_tokens_details=Obj(reasoning_tokens=7))))
    os._exit(21)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run([sys.executable, "-c", program, str(tmp_path)], env=env, timeout=30)
    assert result.returncode == 21
    with recording(tmp_path, resumed=True):
        state = status(tmp_path, instance="demo", timeline=True)
    assert state["timeline"][0]["state"] == "interrupted"
    assert state["cache_breakdown"] == dict(measured_calls=1, cache_read=40, cache_write=10,
                                             uncached=50, output=9)
    assert state["reported_tokens"]["reasoning_tokens"] == 7
    assert "SECRET" not in str(state)
    assert state["llm_calls"]["dispatched"] == 1


def test_timeout_and_unreported_cache_are_not_free_calls(tmp_path):
    with recording(tmp_path):
        try:
            with span("llm.call", dispatched=True, estimated_input_tokens=900):
                raise TimeoutError()
        except TimeoutError:
            pass
        with span("llm.call", dispatched=True, input_tokens=50, output_tokens=1):
            pass
        with span("llm.call", dispatched=True, input_tokens=15, output_tokens=1,
                  cache_read_tokens=11, cache_write_tokens=5):
            pass
    state = status(tmp_path)
    assert state["llm_dispatch_errors"] == {"TimeoutError": 1}
    assert state["llm_calls"]["without_complete_usage"] == 1
    assert state["reported_tokens"]["input_tokens"] == 65
    assert state["cache_breakdown"] == {"missing_cache_calls": 1, "inconsistent_cache_calls": 1}


def test_tool_exception_separate_from_sandbox_timeout_and_assertion(tmp_path):
    from evalium.observability.journal import execution_summary

    with recording(tmp_path):
        try:
            with span("tool.read_source"):
                raise ValueError("private content")
        except ValueError:
            pass
        for outcome in ("timeout", "assertion_failure"):
            with span("sandbox.observe", outcome=outcome):
                pass
    summary = execution_summary(tmp_path)
    assert summary["tool_errors"] == [{"operation": "tool.read_source", "error_type": "ValueError", "count": 1}]
    assert summary["sandbox_outcomes"] == {"assertion_failure": 1, "timeout": 1}
    assert not summary["llm_dispatch_errors"]
    assert "private content" not in str(summary)
