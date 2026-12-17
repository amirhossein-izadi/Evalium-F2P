import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from openhands.sdk.llm import Message, MessageToolCall
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.case import sha
from evalium.generation.api_contracts import api_contracts
from evalium.generation.submission_recovery import recover_submission
from evalium.leakage.inventory import _draft_quality_errors, _verify_trace
from evalium.leakage.recoveries import verify_recoveries
from evalium.provider import Provider


def reply(*parts, origin="completion"):
    return Message(role="assistant", tool_calls=[
        MessageToolCall(name="submit_test", id=str(i), origin=origin,
                        arguments=part if isinstance(part, str) else json.dumps(part))
        for i, part in enumerate(parts)
    ])


SOURCE = {"source": "print('سلام')\n"}
BEHAVIOR = {"behavior": "Check public return value."}


@pytest.mark.parametrize("origin", ["completion", "responses"])
def test_preserve_payload_and_metadata(origin):
    message = reply(BEHAVIOR, SOURCE, {"security_risk": "LOW"}, {"summary": "Run test"}, origin=origin)
    before = message.model_dump()
    fixed, record = recover_submission(message)
    single, = fixed.tool_calls
    assert single.id == "1" and single.origin == origin
    assert json.loads(single.arguments) == {**SOURCE, **BEHAVIOR, "security_risk": "LOW", "summary": "Run test"}
    assert record["source_sha256"] == sha(SOURCE["source"].encode())
    assert record["arguments_sha256"] == sha(single.arguments.encode())
    assert message.model_dump() == before


@pytest.mark.parametrize("parts", [
    (SOURCE,), (SOURCE, SOURCE, BEHAVIOR), (SOURCE, BEHAVIOR, BEHAVIOR),
    ({**SOURCE, **BEHAVIOR}, {"summary": "already complete"}),
    (SOURCE, BEHAVIOR, {"extra": "unknown"}), (SOURCE, {"behavior": "short"}),
    ('{"source":"first","source":"second"}', BEHAVIOR), ("{", BEHAVIOR), ("[]", BEHAVIOR),
    ({"source": "a" * 10001}, BEHAVIOR), ({"source": 1}, BEHAVIOR),
])
def test_never_guess_or_bypass_validation(parts):
    message = reply(*parts)
    fixed, record = recover_submission(message)
    assert fixed is message and record is None


@pytest.mark.parametrize("field,value", [("name", "read_source"), ("id", "0"), ("origin", "responses")])
def test_never_join_mixed_or_ambiguous_calls(field, value):
    message = reply(SOURCE, BEHAVIOR)
    setattr(message.tool_calls[1], field, value)
    assert recover_submission(message) == (message, None)


ISSUE = "Document export fails.\n```python\nimport lib as l\nl.Export()\n```"
API = '''class Export:
    def to(self, target) -> "Export":
        """Choose output for this export."""
        return self

    def emit(self) -> Receipt:
        return Receipt()
'''


def make_package(root):
    lib = root / "lib"
    lib.mkdir(parents=True)
    (lib / "__init__.py").write_text("from .api import Export\n")
    (lib / "api.py").write_text(API)
    (root / "tests").mkdir()
    (root / "tests/test_api.py").write_text("""from lib import Export
import io
def test_old():
    output = io.BytesIO()
    receipt = Export().to(output).emit()
    assert output.getvalue() == b'HIDDEN_ORACLE'

def test_shadow(Export):
    Export().emit()
""")


def test_setup_with_exact_alias_resolution_and_no_oracle(tmp_path):
    make_package(tmp_path)
    record, = api_contracts(tmp_path, ISSUE, [])
    example = record["example"]
    assert example["line"] == 4 and example["path"] == "tests/test_api.py"
    assert example["setup"] == "output = io.BytesIO()\nreceipt = Export().to(output).emit()"
    assert record["methods"][1]["returns"] == "Receipt"
    assert "HIDDEN_ORACLE" not in str(record)
    assert not api_contracts(tmp_path, ISSUE.replace("import lib", "import unrelated"), [])
    assert not api_contracts(tmp_path, ISSUE.replace("l.Export()", "l = other\nl.Export()"), [])
    assert not api_contracts(tmp_path, ISSUE.replace("l.Export()", "l.Export("), [])
    (tmp_path / "lib/api.py").unlink()
    (tmp_path / "lib/api.py").symlink_to(tmp_path / "tests/test_api.py")
    assert not api_contracts(tmp_path, ISSUE, [])


def test_bound_receiver_method_without_fenced_example(tmp_path):
    make_package(tmp_path)
    targets = [{"symbol": "Export.emit", "base_package_bindings": [{"name": "lib.Export"}]}]
    contract, = api_contracts(tmp_path, "plain text", targets)
    assert contract["declaration"]["returns"] == "Receipt"
    with pytest.raises(ValueError, match="requires draft_quality"):
        generation_arms(writer_interventions=["api_contracts"])


@pytest.mark.parametrize("enabled", [True, False])
def test_writer_recovery_real_sdk_fork_and_budget(tmp_path, enabled):
    base, head = tmp_path / "base", tmp_path / "head"
    make_package(base)
    make_package(head)
    (head / "tests/test_api.py").write_text("raise Exception('HEAD_ONLY')")
    requests = []

    def respond(**request):
        i = len(requests)
        requests.append(str(request["messages"]))
        args = {"source": ["first", "fixed", "revision", "revision"][i], **BEHAVIOR}
        parts = [{"source": args["source"]}, BEHAVIOR] if enabled and i < 2 else [args]
        calls = [dict(id=f"t{i}-{j}", type="function",
                      function=dict(name="submit_test", arguments=json.dumps(part))) for j, part in enumerate(parts)]
        message = dict(role="assistant", content=None, tool_calls=calls)
        return ModelResponse(id=f"fixture-{i}", choices=[dict(message=message, finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=10, completion_tokens=5))

    def verify(data, repeats):
        passed = data != b"first"
        head_row = dict(test="t", status="passed", revision="head", test_body_coverage_measured=True,
                        test_body_changed_lines={"lib/api.py": {"eligible": [7], "hit": [7] if passed else []}})
        base_row = dict(test="t", status="assertion_failure" if passed else "passed", revision="base")
        return dict(behavioral_candidate=passed, stable_flip=passed, observations=[base_row, head_row] * repeats)

    case = SimpleNamespace(instance=SimpleNamespace(issue=ISSUE, context=[]), base=base, head=head, patch="public")
    box = SimpleNamespace(case=case, changed={"lib/api.py": [7]}, verify=verify)
    arms = ("baseline", "guided")
    flags = ["draft_quality", "recover_submissions", "api_contracts"] if enabled else ["draft_quality"]
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path,
                      arms=arms, refinement_protocol="matched", direct_draft=True,
                      dispatch_limit=2, draft_dispatch_limit=2, writer_interventions=flags)
    assert len(requests) == 4
    assert ("base_api_contracts" in requests[1]) is enabled
    assert all("HEAD_ONLY" not in r and "HIDDEN_ORACLE" not in r for r in requests)
    usage = json.loads((tmp_path / "draft/usage.json").read_text())
    assert usage["usage_complete"] and usage["dispatch_count"] == 2
    if enabled:
        assert [r["dispatch"] for r in usage["submission_recoveries"]] == [1, 2]
        traces = _verify_trace(tmp_path / "draft", usage)
        verify_recoveries(usage, traces)
        with pytest.raises(ValueError, match="unaccounted"):
            verify_recoveries(dict(usage, submission_recoveries=[]), traces)
        usage["submission_recoveries"][0]["behavior_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="disagree"):
            verify_recoveries(usage, traces)
    else:
        assert "submission_recoveries" not in usage
    for arm in arms:
        assert (tmp_path / arm / "candidate-1.py").read_bytes() == b"fixed"
        assert not json.loads((tmp_path / arm / "usage.json").read_text()).get("submission_recoveries")
    assert not _draft_quality_errors(tmp_path, arms, 2)


@pytest.mark.parametrize("metadata", [{}, {"behavior": "probe"}])
def test_description_recovery_preserves_source_and_requires_evidence(metadata):
    from evalium.generation.submission_recovery import recover_single_description

    code = "class T(unittest.TestCase):\n def test_x(self): self.assertEqual(f(), 2)\n"
    message = reply({"source": code, **metadata})
    fixed, record = recover_single_description(message)
    raw = fixed.tool_calls[0].arguments
    assert json.loads(raw)["source"] == code
    assert "self.assertEqual" in json.loads(raw)["behavior"]
    assert message.tool_calls[0].arguments != raw
    usage = dict(submission_recoveries=[dict(record, dispatch=1)], dispatch_count=1,
                 sdk_turns=[dict(start_event_index=0, event_count=1, conversation_id="c")],
                 chat_dispatches=[dict(returned_tools=["submit_test"])])
    traces = {"c": [dict(kind="ActionEvent", tool_name="submit_test", tool_call=dict(arguments=raw))]}
    verify_recoveries(usage, traces)
    with pytest.raises(ValueError):
        verify_recoveries(dict(usage, submission_recoveries=[]), traces)
    usage["submission_recoveries"][0]["original_behavior"] = "other"
    with pytest.raises(ValueError):
        verify_recoveries(usage, traces)


@pytest.mark.parametrize("args", [
    {"source": "pass"}, {"source": "def test_x(: assert 1"},
    {"source": "def test_x(): pass"}, {"source": "def test_x(): assert 1", "behavior": None},
    {"source": "def test_x(): assert 1", "behavior": "a" * 1501},
    {"source": "def test_x(): assert 1", "extra": "a"},
    {"source": "def test_x(): assert 1\ndef test_y(): assert 2"},
    '{"source":"pass","source":"def test_x(): assert 1"}',
])
def test_bad_test_or_ambiguous_description_stays_invalid(args):
    from evalium.generation.submission_recovery import recover_single_description

    message = reply(args)
    assert recover_single_description(message) == (message, None)


@pytest.mark.parametrize("check", [
    "self.assertTrue(True)", "self.assertFalse(False, msg)",
    "self.assertEqual(2, 2, str(actual))", "assert True", "assert 42 == 42",
])
def test_probe_with_only_a_constant_check_is_not_salvaged(check):
    from evalium.generation.submission_recovery import recover_single_description

    source = "class T(unittest.TestCase):\n def test_x(self):\n  print(actual)\n  " + check
    message = reply({"source": source, "behavior": "probe"})
    assert recover_single_description(message) == (message, None)


def test_short_description_through_sdk_keeps_bytes_and_cost(tmp_path):
    code = "import unittest\nclass T(unittest.TestCase):\n def test_x(self): self.assertEqual(f(), 7)\n"
    submitted = []

    def respond(**_):
        call = dict(id="submit1", type="function", function=dict(name="submit_test",
                    arguments=json.dumps({"source": code, "behavior": "probe"})))
        return ModelResponse(id="reply", choices=[dict(finish_reason="tool_calls",
                             message=dict(role="assistant", content=None, tool_calls=[call]))],
                             usage=dict(prompt_tokens=1, completion_tokens=9))

    def verify(data, repeats):
        submitted.append(data)
        return dict(behavioral_candidate=False, stable_flip=False,
                    observations=[dict(revision=s, status="passed", test="x")
                                  for s in ["base", "head"]] * repeats)

    case = SimpleNamespace(instance=SimpleNamespace(issue=ISSUE, context=[]), base=tmp_path, head=tmp_path, patch="x")
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(SimpleNamespace(case=case, changed={}, verify=verify),
                      Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path,
                      arms=(), refinement_protocol="matched", direct_draft=True, dispatch_limit=2,
                      draft_dispatch_limit=2, writer_interventions=["recover_submissions"])
    assert submitted == [code.encode()]
    usage = json.loads((tmp_path / "draft/usage.json").read_text())
    assert usage["dispatch_count"] == 1
    assert usage["submission_recoveries"][0]["kind"] == "source_index"
    verify_recoveries(usage, _verify_trace(tmp_path / "draft", usage))
