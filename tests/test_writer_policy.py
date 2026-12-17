import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from openhands.sdk.llm import Message, MessageToolCall
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.generation.public_surface import public_surface
from evalium.generation.submission_recovery import limit_submissions
from evalium.leakage.inventory import _verify_trace
from evalium.leakage.recoveries import verify_recoveries
from evalium.provider import Provider


@pytest.mark.parametrize("source", [
    "import pkg._core as public", "from lib import _foo as run", "from lib._tools import fn",
    "getattr(result, '_state')", "thing._value = data", "assert obj._internal() == 42",
    "hasattr(x, '_api')", "delattr(x, '_data')", "setattr(x, '_key', 3)",
])
def test_explicit_private_access(source):
    assert public_surface(source)["status"] == "private_access"


def test_helpers_aliases_and_strings():
    assert public_surface("""import pkg as _local
class Test:
    def _helper(self):
        return _local.public()
    def test_use(self):
        self._helper()
        self.assertEqual('_private', obj.__str__())
""")["status"] == "no_explicit_private_access"
    assert public_surface("(")["status"] == "unparsed"


@pytest.mark.parametrize("origin", ["completion", "responses"])
def test_only_first_complete_submission_and_keep_reads(origin):
    def call(i, name, source):
        return MessageToolCall(name=name, origin=origin, id=str(i),
                               arguments=json.dumps({"source": source, "behavior": "Check actual value"}))
    calls = [call(0, "read_source", "read"), call(1, "submit_test", ""),
             call(2, "submit_test", "first"), call(3, "submit_test", "later")]
    reply = Message(role="assistant", tool_calls=calls)
    result, record = limit_submissions(reply)
    assert record["selected"] == 1 and len(record["returned"]) == 3
    assert result.tool_calls == [calls[0], calls[2]] and reply.tool_calls == calls
    assert limit_submissions(result) == (result, None)


def test_single_requires_fragment_recovery():
    with pytest.raises(ValueError, match="recover_submissions"):
        generation_arms(writer_interventions=["single_submission"])


@pytest.mark.parametrize("native", [True, False])
def test_public_repair_has_no_free_retry_and_never_runs_batches(tmp_path, native):
    requests, executions = [], []
    def respond(**request):
        if native:
            assert request["parallel_tool_calls"] is False
        else:
            assert "parallel_tool_calls" not in request
        prompt = str(request["messages"])
        assert "Emit exactly one" in prompt and "Private imports" in prompt
        if requests:
            assert "private_access" in prompt
        source = "assert record._data" if not requests else "assert record.data"
        requests.append(source)
        calls = [dict(id=f"id-{len(requests)}-{i}", type="function",
                      function=dict(name="submit_test", arguments=json.dumps({
                          "source": proposal, "behavior": "Check the public value"
                      }))) for i, proposal in enumerate((source, "other", "other"))]
        return ModelResponse(id=str(len(requests)), choices=[dict(message=dict(role="assistant", tool_calls=calls),
                                                                 finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=100, completion_tokens=45))

    def verify(data, repeats):
        executions.append(data)
        obs = [dict(test="t", revision=side, status="passed" if side=="head" else "assertion_failure")
               for _ in range(repeats) for side in ("base", "head")]
        return dict(behavioral_candidate=True, stable_flip=True, observations=obs)

    case = SimpleNamespace(base=tmp_path, head=tmp_path, patch="diff",
                           instance=SimpleNamespace(issue="Validate", context=[]))
    box = SimpleNamespace(case=case, changed={}, verify=verify)
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path,
                      arms=(), refinement_protocol="matched", direct_draft=True,
                      dispatch_limit=2, draft_dispatch_limit=2,
                      writer_interventions=["draft_quality", "recover_submissions", "single_submission", "public_surface"]
                      + (["native_single_call"] if native else []))
    assert executions == [b"assert record.data"]
    draft = tmp_path / "draft"
    usage = json.loads((draft / "usage.json").read_text())
    assert usage["dispatch_count"] == 2 and usage["reported_token_totals"]["completion_tokens"] == 90
    assert len(usage["submission_recoveries"]) == 2
    traces = _verify_trace(draft, usage)
    verify_recoveries(usage, traces, single=True)
    with pytest.raises(ValueError):
        verify_recoveries(usage, traces)
    usage["submission_recoveries"][0]["selected"] = 1
    with pytest.raises(ValueError):
        verify_recoveries(usage, traces, single=True)


def test_public_audit_binds_selection_and_checks_paths(tmp_path):
    from evalium.case import sha
    from evalium.leakage.inventory import _verify_public_history

    candidate = tmp_path / "candidate-1.py"
    selected = tmp_path / "selected.py"
    public = b"assert thing.value"
    private = b"assert thing._value"
    candidate.write_bytes(public)
    selected.write_bytes(public)
    row = {"artifact": candidate.name, "sha256": sha(public)}
    _verify_public_history(tmp_path, [row])
    selected.write_bytes(private)
    with pytest.raises(ValueError, match="absent"):
        _verify_public_history(tmp_path, [row])
    candidate.write_bytes(private)
    with pytest.raises(ValueError, match="digest"):
        _verify_public_history(tmp_path, [row])
    with pytest.raises(ValueError, match="private API"):
        _verify_public_history(tmp_path, [dict(row, sha256=sha(private))])
    with pytest.raises(ValueError, match="path"):
        _verify_public_history(tmp_path, [dict(row, artifact="../candidate-1.py")])
