import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.generation.tools.prerequisites import check_prerequisites
from evalium.leakage.inventory import _draft_quality_errors
from evalium.provider import Provider
from evalium.worker.candidate import load_candidate, run_suite
from evalium.worker.coverage_metrics import TestBodyContext


FLAGS = ["draft_quality", "failure_repair", "iterative_repair", "prerequisite_checks"]
SOURCE = "def test_resource():\n    with store.open():\n        pass\n"
EVIDENCE = dict(kind="missing_binding", test_line=2, missing="store")


def fixture(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_db.py").write_text(
        "from package import store\nclass Example(IsolatedCase):\n    def test_resource(self): store.open()\n"
    )
    case = SimpleNamespace(base=tmp_path, head=tmp_path, instance=SimpleNamespace(issue="Read a resource", context=[]),
                           patch="public patch")
    return SimpleNamespace(case=case, changed={}, observe=Mock(return_value=dict(
        status="error", exception="DatabaseError", detail="cannot run in an atomic transaction private-value"
    )))


def test_base_citations_and_isolated_probe(tmp_path):
    box = fixture(tmp_path)
    data = check_prerequisites(box, SOURCE, EVIDENCE)
    assert "private-value" not in json.dumps(data)
    assert data["matches"][0]["test_bases"] == ["IsolatedCase"]
    assert data["matches"][0]["import_line"] == 1
    assert data["candidate"] != data["probe_sha256"]
    assert data["observed"]["base"]["blocker"] == "transaction_conflict"
    calls = [c.args for c in box.observe.call_args_list]
    assert [a[0] for a in calls] == ["base", "head"]
    assert all(a[2] == "prerequisites" and b"from package import store" in a[1] for a in calls)


def test_ambiguous_or_shadowed_binding_never_guessed(tmp_path):
    box = fixture(tmp_path)
    path = tmp_path / "tests/test_other.py"
    path.write_text("from elsewhere import store\nstore.open()\n")
    assert check_prerequisites(box, SOURCE, EVIDENCE)["status"] == "uncertain_binding"
    path.unlink()
    assert check_prerequisites(box, SOURCE.replace("resource()", "resource(store)"), EVIDENCE)["status"] == "uncertain_binding"
    assert check_prerequisites(box, SOURCE, {"kind": "assertion"})["status"] == "not_applicable"
    box.observe.assert_not_called()


def test_fixture_error_only_changes_diagnostic_mode(tmp_path):
    path = tmp_path / "test_fixture.py"
    path.write_text("import unittest\nclass T(unittest.TestCase):\n    @classmethod\n"
                    "    def setUpClass(cls): raise RuntimeError('bad fixture')\n    def test_a(self): pass\n")
    def run(probe):
        return run_suite(load_candidate(path), str(path), TestBodyContext(), diagnose=probe)

    assert run(False)["status"] == "nonstandard_outcome"
    diagnostic = run(True)
    assert diagnostic["status"] == "fixture_error" and diagnostic["exception"] == "RuntimeError"


def test_model_deadline_is_visible_and_overridable():
    for seconds in (180, 300):
        options = {} if seconds == 180 else {"request_timeout_seconds": seconds}
        model = Provider("gpt-4o-mini", SecretStr("fixture"), {}, **options)
        assert model.runtime_settings()["request_timeout_seconds"] == seconds


@pytest.mark.parametrize("flag", ["iterative_repair", "prerequisite_checks"])
def test_intervention_dependencies(flag):
    with pytest.raises(ValueError, match="requires"):
        generation_arms(writer_interventions=[flag], refinement_protocol="matched")


@pytest.mark.parametrize("limit,mode,stop,count", [
    (2, "normal", "budget_exhausted", 1),
    (4, "normal", "behavioral", 2),
    (4, "duplicate", "no_new_submission", 1),
    (3, "control", "behavioral", 2),
    (4, "timeout", "model_timeout", 1),
])
def test_iteration_forks_and_trace_reconciliation(tmp_path, limit, mode, stop, count):
    from litellm import Timeout

    box = fixture(tmp_path)
    sent = []

    def respond(**request):
        tools = {t["function"]["name"] for t in request["tools"]}
        messages = str(request["messages"])
        if tools == {"submit_test"}:
            if sent and mode == "timeout":
                raise Timeout(message="timeout", model="gpt-4o-mini", llm_provider="openai")
            if sent:
                assert ("transaction_conflict" in messages) == (mode != "control")
            code = SOURCE if not sent or mode == "duplicate" else "step" + str(len(sent))
        else:
            code = "revision"
        sent.append(code)
        args = json.dumps(dict(source=code, behavior="Read a resource"))
        action = dict(id=f"c{len(sent)}", type="function", function=dict(name="submit_test", arguments=args))
        msg = dict(role="assistant", content=None, tool_calls=[action])
        return ModelResponse(id="fixture", choices=[dict(message=msg, finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=40, completion_tokens=10))

    def verify(data, repeats):
        valid = data == b"step2"
        row = dict(status="error", exception="NameError", test="t", failure_fingerprint="name",
                   test_line=2, detail="NameError: name 'store' is not defined")
        if data == b"step1":
            row.update(exception="ValueError", detail="bad setup")
        if valid:
            row.update(status="assertion_failure", exception="AssertionError")
        return dict(behavioral_candidate=valid, stable_flip=valid, observations=[
            dict(revision=side, **(dict(test="t", status="passed") if valid and side=="head" else row))
            for _ in range(repeats) for side in ("base", "head")
        ])

    box.verify = verify
    flags = FLAGS[:-1] if mode == "control" else FLAGS
    arms = ("baseline", "guided")
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path, arms=arms,
                      refinement_protocol="matched", direct_draft=True, dispatch_limit=2,
                      draft_dispatch_limit=limit, writer_interventions=flags)
    path = tmp_path / "draft/draft-quality.json"
    record = json.loads(path.read_bytes())
    assert record["stop"] == stop and record["extra_dispatches"] == count
    if mode == "control":
        box.observe.assert_not_called()
    for arm in arms:
        assert (tmp_path / arm / "candidate-1.py").read_text() == ("step2" if stop == "behavioral" else SOURCE)
    def audit():
        return _draft_quality_errors(tmp_path, arms, limit, iterative=True, prerequisites=mode != "control")
    assert not audit()
    record["steps"][0]["input"] = "wrong draft"
    path.write_text(json.dumps(record))
    assert audit()


def test_fixture_registration_is_grounded_in_candidate_without_revealing_values(tmp_path):
    box = fixture(tmp_path)
    box.observe.return_value = {
        "status": "fixture_error", "exception": "ValueError",
        "detail": "ValueError: available plugins not subset of installed plugins, extra: pretend_ext",
    }
    source = "class Suite(Test):\n    allowed_plugins = ['pretend_ext']\n    other = ['something']\n"
    data = check_prerequisites(box, source, {"kind": "lifecycle"})
    assert "pretend_ext" not in json.dumps(data)
    assert data["observed"]["head"]["blocker"] == "unavailable_fixture"
    assert data["observed"]["head"]["declarations"] == [{"setting": "allowed_plugins", "line": 2}]


def test_command_requires_an_execution_call(tmp_path):
    box = fixture(tmp_path)
    evidence = dict(kind="file", missing="formatter", test_line=1)
    for call, status in [("run", "observed_missing_command"), ("read", "observed_missing_file")]:
        data = check_prerequisites(box, f"client.{call}(['formatter'])", evidence)
        assert data["status"] == status
    box.observe.assert_not_called()
