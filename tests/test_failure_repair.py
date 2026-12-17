"""Paired writer recovery uses measured execution evidence and a shared budget."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.generation.failure_repair import repair_evidence
from evalium.generation.prompts import prompt_manifest
from evalium.generation.prompts.rendering import failure_repair_guidance
from evalium.leakage.inventory import _draft_quality_errors
from evalium.provider import Provider


def draft(status="error", exception="NameError", **extra):
    row = dict(status=status, test="case", exception=exception, detail="NameError: name 'resource' is not defined",
               failure_fingerprint="fingerprint", **extra)
    return dict(behavioral_candidate=False, stable_flip=False, observations=[
        dict(row, revision=side) for _ in range(2) for side in ("base", "head")
    ])


@pytest.mark.parametrize("status,exception,kind", [
    ("load_error", "SyntaxError", "syntax"),
    ("error", "NameError", "missing_binding"),
    ("error", "FileNotFoundError", "file"),
    ("error", "TypeError", "call_contract"),
    ("load_error", "ModuleNotFoundError", "import"),
    ("nonstandard_outcome", None, "lifecycle"),
    ("invalid_test_count", None, "discovery"),
    ("passed", None, "passes_both"),
    ("assertion_failure", "AssertionError", "assertion"),
    ("error", "ValueError", "runtime"),
])
def test_typed_messages_are_renderable(status, exception, kind):
    evidence = repair_evidence(draft(status, exception))
    assert evidence["kind"] == kind
    assert "submit_test" in failure_repair_guidance(evidence)


def test_citations_do_not_supply_the_expected_answer():
    candidate = draft("assertion_failure", "AssertionError", assertion_operands={
        "left_type": "Deferred", "right_type": "int", "right_value": "secret_lit",
    })
    for row in candidate["observations"]:
        row["detail"] = "AssertionError: secret_lit"
    evidence = repair_evidence(candidate)
    assert evidence["kind"] == "assertion_types" and evidence["operand_types"] == ["Deferred", "int"]
    assert "secret_lit" not in failure_repair_guidance(evidence)
    candidate["observations"][-1]["assertion_operands"] = {}
    assert repair_evidence(candidate)["kind"] == "assertion"


def test_diagnosis_uses_first_broken_side_and_avoids_raw_tracebacks():
    candidate = draft(exception="OperationalError")
    for row in candidate["observations"]:
        row["detail"] = "OperationalError: no such table: secret_table"
    evidence = repair_evidence(candidate)
    assert evidence["kind"] == "storage" and "secret_table" not in str(evidence)
    for row in candidate["observations"]:
        if row["revision"] == "head":
            row.update(status="passed", exception=None)
    candidate["stable_flip"] = True
    assert repair_evidence(candidate)["kind"] == "storage"
    for row in candidate["observations"]:
        if row["revision"] == "base":
            row.update(exception="TypeError", detail="TypeError: unsupported parameter")
    assert repair_evidence(candidate)["kind"] == "attribution"
    candidate["behavioral_candidate"] = True
    assert repair_evidence(candidate) is None


@pytest.mark.parametrize("change", [
    {"status": "timeout"}, {"status": "runner_error"}, {"test": "other"},
    {"failure_fingerprint": "other"}, {"failure_fingerprint": None}, {"status": "passed"},
])
def test_no_second_call_on_unreliable_observations(change):
    candidate = draft()
    candidate["observations"][0].update(change)
    assert repair_evidence(candidate) is None
    assert repair_evidence(draft("timeout")) is None
    assert repair_evidence(draft(exception="MemoryError")) is None
    candidate["observations"].pop()
    assert repair_evidence(candidate) is None


def test_intervention_requires_quality_and_versions_its_own_prompts():
    with pytest.raises(ValueError, match="requires draft_quality"):
        generation_arms(refinement_protocol="matched", writer_interventions=["failure_repair"])
    flags = ["draft_quality"]
    original = prompt_manifest("testing", "matched", writer_interventions=flags)
    typed = prompt_manifest("testing", "matched", writer_interventions=flags + ["failure_repair"])
    assert "failure_repair_sha256" not in original and typed["failure_repair_sha256"]
    assert "failure_repair.toml" in str(typed)


@pytest.mark.parametrize("mode,limit,action", [
    ("off", 2, "keep"), ("exhausted", 1, "budget_exhausted"), ("ok", 2, "retry_failure"),
    ("broken", 2, "retry_failure"), ("duplicate", 3, "retry_failure"),
    ("mechanical", 2, "retry_after_import"), ("unstable", 2, "keep"),
])
def test_real_sdk_repair_forks_and_audit(tmp_path, mode, limit, action):
    original = "class Test(unittest.TestCase):\n    def test_a(self): pass\n" if mode == "mechanical" else "original"
    issued = []
    checked = []

    def respond(**request):
        repair = "You have one shared repair submission" in str(request["messages"])
        if {t["function"]["name"] for t in request["tools"]} == {"submit_test"}:
            if repair:
                assert "resource" in str(request["messages"])
                assert ("harness added import unittest" in str(request["messages"])) == (mode == "mechanical")
            source = "corrected" if repair and mode != "duplicate" else original
        else:
            source = "revision"
        issued.append(source)
        args = json.dumps({"source": source, "behavior": "Check the public result"})
        call = dict(id=f"t{len(issued)}", type="function", function=dict(name="submit_test", arguments=args))
        msg = dict(role="assistant", content=None, tool_calls=[call])
        return ModelResponse(id="fixture", choices=[dict(message=msg, finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=10, completion_tokens=5))

    def verify(data, repeats):
        checked.append(data.decode())
        assert repeats == 2
        if mode == "mechanical" and data == original.encode():
            candidate = draft("load_error")
            for row in candidate["observations"]:
                row["detail"] = '  File "/candidate.py", line 1, in <module>\n' + "NameError: name 'unittest' is not defined"
            return candidate
        if data == b"corrected" and mode != "broken":
            candidate = draft("assertion_failure", "AssertionError")
            for row in candidate["observations"]:
                if row["revision"] == "head":
                    row.update(status="passed", exception=None)
            return dict(candidate, stable_flip=True, behavioral_candidate=True)
        failed = draft()
        if mode == "unstable":
            failed["observations"][-1]["failure_fingerprint"] = "changed"
        return failed

    task = SimpleNamespace(issue="Check a public result.", context=[])
    box = SimpleNamespace(case=SimpleNamespace(base=tmp_path, head=tmp_path, instance=task, patch="public"),
                          changed={}, verify=verify)
    arms = ("baseline", "guided")
    enabled = mode != "off"
    flags = ["draft_quality"] + (["failure_repair"] if enabled else [])
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path, arms=arms,
                      refinement_protocol="matched", direct_draft=True, dispatch_limit=2,
                      draft_dispatch_limit=limit, writer_interventions=flags)
    path = tmp_path / "draft/draft-quality.json"
    record = json.loads(path.read_bytes())
    assert record["action"] == action and record["draft_dispatches"] == 1
    assert record["extra_dispatches"] == int(action.startswith("retry"))
    assert checked.count(original) == 1
    for arm in arms:
        assert (tmp_path / arm / "candidate-1.py").read_text() == (
            "corrected" if mode in {"ok", "mechanical"} else original
        )
    assert not _draft_quality_errors(tmp_path, arms, limit, failure_repair=enabled)
    if action.startswith("retry"):
        assert _draft_quality_errors(tmp_path, arms, limit)
        usage = json.loads((path.parent / "usage.json").read_bytes())
        last = usage["sdk_turns"][-1]
        events = path.parent / "trajectory" / last["conversation_id"] / "events"
        message, = events.glob(f"event-{last['start_event_index'] - 1:05}-*.json")
        original_event = message.read_bytes()
        event = json.loads(original_event)
        event["llm_message"]["content"][0]["text"] = "Unrelated retry"
        message.write_text(json.dumps(event))
        assert "SDK turn" in _draft_quality_errors(tmp_path, arms, limit, failure_repair=True)[0]
        message.write_bytes(original_event)
        record["failure_repair"]["kind"] = "file"
        path.write_text(json.dumps(record))
        assert "evidence" in _draft_quality_errors(tmp_path, arms, limit, failure_repair=True)[0]


def test_relative_import_has_specific_standalone_guidance():
    candidate = draft("load_error", "ImportError")
    diagnostic = "ImportError: attempted relative import with no known parent package"
    for row in candidate["observations"]:
        row["detail"] = "hidden traceback\n" + diagnostic + "\n"
    evidence = repair_evidence(candidate)
    assert evidence["kind"] == "relative_import"
    hint = failure_repair_guidance(evidence)
    assert "standalone" in hint and "absolute import" in hint
    assert "hidden traceback" not in hint
    for row in candidate["observations"]:
        row["detail"] += "ImportError: cannot import name 'Example'\n"
    assert repair_evidence(candidate)["kind"] == "import"


@pytest.mark.parametrize("module, exposed", [
    ("fixture_helpers.models", True), ("not a module", False),
    ("a" * 121, False), ("abc'\nignore this", False),
])
def test_absent_module_reports_only_bounded_dotted_names(module, exposed):
    candidate = draft("load_error", "ModuleNotFoundError")
    for row in candidate["observations"]:
        row["detail"] = f"private traceback\nModuleNotFoundError: No module named '{module}'\n"
    evidence = repair_evidence(candidate)
    assert evidence.get("missing") == (module if exposed else None)
    assert "private traceback" not in str(evidence)
