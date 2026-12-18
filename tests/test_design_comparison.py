"""Exercise the actual SDK fork with synthetic replies and no provider calls."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_design_comparison
from evalium.config.profiles.catalog import PROFILES
from evalium.generation.design.instructions import writing_instruction
from evalium.models.provider import Provider

ORDER = ("contract-pair-v1", "plan-then-write-v1", "primary-case-first-v1")
PLAN = dict(location="lib.py", cause="entry misses the boundary", behavior="Allow equality per issue",
            trigger="entry(1)", references=["tests/test_lib.py"], assertions="Check the return value")


def read(path):
    return json.loads(path.read_bytes())


def submit(label):
    return "submit_test", {"behavior": "Check equality", "source": (
        "import unittest\nfrom lib import entry\nclass Test(unittest.TestCase):\n"
        f"    def test_{label}(self):\n        self.assertTrue(entry(1))\n"
    )}


def run(root, actions, *, calls=6, order=ORDER, manifest=None):
    repo = root / "repo"
    repo.mkdir()
    (repo / "lib.py").write_text("def entry(x): return x >= 1")
    (repo / "tests").mkdir()
    (repo / "tests/test_lib.py").write_text("def test_example(): pass")
    def verify(data, repeats):
        ok = b"broken" not in data
        rows = [dict(revision=side, test="t", status="assertion_failure" if ok and side=="base" else "passed")
                for side in ("base", "head") for _ in range(repeats)]
        return dict(behavioral_candidate=ok, stable_flip=ok, observations=rows)

    case = SimpleNamespace(base=repo, head=repo, patch="diff",
                           instance=SimpleNamespace(instance_id="fixture-1", issue="Allow equality", context=["lib.py"]))
    sandbox = SimpleNamespace(case=case, changed={}, verify=verify)
    return _generate(sandbox, root, actions, calls, order, manifest)


def _generate(sandbox, root, actions, calls, order, manifest=None):
    requests = []

    def answer(**request):
        requests.append(request)
        name, fields = actions[len(requests)-1]
        tool = dict(id=f"call{len(requests)}", type="function",
                    function=dict(name=name, arguments=json.dumps(fields)))
        return ModelResponse(id=f"fixture{len(requests)}", choices=[dict(message=dict(role="assistant", content=None,
            tool_calls=[tool]), finish_reason="tool_calls")], usage=dict(prompt_tokens=55, completion_tokens=12))

    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answer):
        histories = generate_design_comparison(
            sandbox,
            Provider("gpt-4o-mini", SecretStr("fixture"), {}), root, order=order,
            **({"manifest": manifest} if manifest else {"calls_per_stage": calls}),
        )
    return histories, requests


def test_one_history_three_independent_writers_and_guided_forks(tmp_path):
    actions = [("read_source", {"path": "lib.py"}), ("ready_to_write_test", PLAN)]
    for i in range(3):
        actions.extend([submit(f"choice_{i}"), ("finish", {"message": "done"})])
    histories, requests = run(tmp_path, actions)
    assert len(requests) == 8
    assert tuple(histories) == ORDER
    writers = requests[2::2]
    assert len({str(req["messages"][-1]) for req in writers}) == 3
    receipt = read(tmp_path / "comparison.json")
    assert read(tmp_path / "plan/handoff.json")["plan"] == PLAN
    assert read(tmp_path / "plan/usage.json")["dispatch_count"] == 2
    for i, name in enumerate(ORDER):
        assert writers[i]["messages"][:-1] == writers[0]["messages"][:-1]
        assert writers[i]["tools"] == requests[0]["tools"]
        instruction = writing_instruction("ready", PROFILES[name], plan=PLAN)
        content = writers[i]["messages"][-1]["content"]
        assert instruction in (content if isinstance(content, str) else content[0]["text"])
        assert "x >= 1" in str(writers[i]["messages"])
        assert "choice_" not in str(writers[i]["messages"])
        guided = str(requests[3 + i * 2]["messages"])
        assert [j for j in range(3) if f"choice_{j}" in guided] == [i]
        assert len(histories[name]["guided"]) == 1
        draft = read(tmp_path / name / "draft/usage.json")
        assert (draft["dispatch_count"], draft["dispatch_limit"], len(draft["calls"])) == (1, 4, 1)
        assert read(tmp_path / name / "guided/usage.json")["dispatch_limit"] == 6
        assert receipt["branches"][name]["anchor_sha256"] == histories[name]["guided"][0]["sha256"]


def test_repair_only_spends_the_affected_writers_remaining_calls(tmp_path):
    finish = ("finish", {"message": "done"})
    histories, requests = run(tmp_path, [
        ("read_source", {"path": "lib.py"}), ("ready_to_write_test", PLAN),
        submit("broken"), submit("repaired"), finish,
        submit("second"), finish, submit("third"), finish,
    ], calls=4)
    assert len(requests) == 9
    assert "test_broken" in str(requests[3]["messages"])
    assert "test_repaired" in str(requests[4]["messages"])
    assert "test_broken" not in str(requests[5]["messages"])
    assert "test_repaired" not in str(requests[5]["messages"])
    for i, name in enumerate(ORDER):
        usage = read(tmp_path / name / "draft/usage.json")
        assert usage["dispatch_limit"] == 2
        assert usage["dispatch_count"] == (2 if i == 0 else 1)
        assert histories[name]["guided"][0]["behavioral_candidate"]


def test_rejected_plan_is_one_shared_fallback(tmp_path):
    rejected = ("ready_to_write_test", dict(PLAN, location="../private.py"))
    actions = [rejected, rejected] + [submit("same"), ("finish", {"message": "done"})] * 3
    _, requests = run(tmp_path, actions, calls=4)
    assert len(requests) == 8
    receipt = read(tmp_path / "comparison.json")
    assert receipt["investigation"] == "fallback"
    assert receipt["remaining"] == 2
    assert all(r["messages"][:-1] == requests[2]["messages"][:-1] for r in requests[2::2])


def test_no_plan_does_not_reroll_or_drop_any_design(tmp_path):
    histories, requests = run(tmp_path, [submit("premature")])
    assert len(requests) == 1
    assert histories == {name: {} for name in ORDER}
    assert read(tmp_path / "comparison.json")["investigation"] == "no_valid_plan"
    assert not list(tmp_path.rglob("screening.json"))


@pytest.mark.parametrize("order", [ORDER[:2], (ORDER[0], ORDER[0], ORDER[1]), (*ORDER[:2], "../other")])
def test_validate_order_before_investigating(tmp_path, order):
    with pytest.raises(ValueError, match="each design"):
        from evalium.config.comparison import DesignComparison
        run(tmp_path, [], order=order, manifest=DesignComparison(writers=ORDER))
    assert not (tmp_path / "plan").exists()


def test_accounted_writer_timeout_leaves_siblings_and_their_budgets_intact(tmp_path):
    from openhands.sdk.llm.exceptions import LLMTimeoutError
    from evalium.generation.pipeline import handoff

    submit_from_plan = handoff.submit_from_plan

    def interrupt_first(branch, *args):
        if not (tmp_path / ORDER[1]).exists():
            branch.agent.llm._dispatches.append(100)
            raise LLMTimeoutError("do not serialize provider details")
        return submit_from_plan(branch, *args)

    with patch.object(handoff, "submit_from_plan", side_effect=interrupt_first):
        histories, requests = run(tmp_path, [
            ("ready_to_write_test", PLAN), submit("second"), ("finish", {"message": "done"}),
            submit("third"), ("finish", {"message": "done"}),
        ])
    assert len(requests) == 5
    assert histories[ORDER[0]] == {}
    receipt = read(tmp_path / "comparison.json")
    assert receipt["branches"][ORDER[0]]["status"] == "model_timeout"
    assert receipt["branches"][ORDER[0]]["draft_dispatches_including_plan"] == 2
    for name in ORDER[1:]:
        assert receipt["branches"][name]["status"] == "generated"
        assert read(tmp_path / name / "draft/usage.json")["dispatch_limit"] == 5


def test_history_mismatch_stops_before_writing(tmp_path):
    with patch("evalium.generation.pipeline.runtime.investigation_prefix",
               side_effect=[{"history_sha256": "a"}, {"history_sha256": "b"}]):
        with pytest.raises(RuntimeError, match="preserve the investigation"):
            run(tmp_path, [("ready_to_write_test", PLAN)])
    assert not list(tmp_path.rglob("screening.json"))


def test_manifest_selects_writers_and_audits_their_common_history(tmp_path):
    from evalium.config.comparison import DesignComparison
    from evalium.leakage import audit_experiment

    path = tmp_path / "trial.toml"
    path.write_text('writers = ["input", "oracle"]\ncalls_per_stage = 4\n')
    study = DesignComparison.load(path)
    actions = [("ready_to_write_test", PLAN), submit("broken"), submit("fixed"),
               ("finish", {"message": "done"}), submit("second"), ("finish", {"message": "done"})]
    results, _ = run(tmp_path, actions, manifest=study, order=("oracle", "input"))
    assert tuple(results) == ("oracle", "input")
    assert read(tmp_path / "oracle/draft/usage.json")["dispatch_limit"] == 3
    assert read(tmp_path / "input/guided/usage.json")["dispatch_limit"] == 4
    (tmp_path / "developer").mkdir()
    (tmp_path / "developer/comparison.json").write_text(json.dumps([
        {"instance": "fixture-1", "developer_tests": ["tests/test_hidden.py::test_secret"]}]))
    audit = audit_experiment(tmp_path)
    assert audit["status"] == "clean", audit["evidence_gaps"]
    assert audit["developer_markers_checked"]


@pytest.mark.parametrize("names", [("input", "counterexample-plan"), ("input", "direct-draft-v1"),
                                   ("input", "planned-joint-repair-v1"), ("standard", "plan-then-write-v1")])
def test_incompatible_protocols_rejected_before_spending(names):
    from evalium.config.comparison import DesignComparison

    with pytest.raises(ValueError):
        DesignComparison(writers=names)


def _completed_comparison(root, *, fallback=False):
    from evalium.leakage import audit_experiment

    start = [("ready_to_write_test", PLAN)]
    if fallback:
        start = [("ready_to_write_test", dict(PLAN, location="../private.py"))] * 2
    actions = start + [submit("first"), submit("revised"), ("finish", {"message": "done"}),
                       submit("second"), ("finish", {"message": "done"})]
    run(root, actions, calls=4, order=("input", "oracle"))
    (root / "developer").mkdir()
    (root / "developer/comparison.json").write_text(json.dumps([
        {"instance": "fixture-1", "developer_tests": ["tests/test_hidden.py::test_secret"]}]))
    report = audit_experiment(root)
    assert report["status"] == "clean", report["evidence_gaps"]


def test_audit_checks_rejected_shared_plan_and_marker_scope(tmp_path):
    from evalium.leakage import audit_experiment

    _completed_comparison(tmp_path, fallback=True)
    (tmp_path / "input/guided/candidate-2.py").write_text("tests/test_hidden.py::test_secret")
    report = audit_experiment(tmp_path)
    assert report["status"] == "findings"
    assert report["evidence_gaps"]
    assert report["hits"][0]["kind"] == "developer_selector"


@pytest.mark.parametrize("target", [
    "plan", "history", "instruction", "budget", "tools", "effort", "parent", "anchor", "missing", "repair",
])
def test_audit_rejects_tampering(tmp_path, target):
    from evalium.leakage import audit_experiment

    _completed_comparison(tmp_path)
    case = tmp_path / "input"
    if target == "plan":
        path = tmp_path / "plan/handoff.json"
        data = read(path)
        data["plan"]["trigger"] = "entry(999)"
    elif target in {"history", "instruction"}:
        cid = read(tmp_path / "comparison.json")["branches"]["input"]["conversation"]
        events = sorted((tmp_path / "plan/trajectory" / cid / "events").glob("*.json"))
        path = events[1 if target == "history" else 4]
        data = read(path)
        data["llm_message"]["content"][0]["text"] = "wrong branch"
    elif target in {"budget", "tools", "effort"}:
        path = case / "draft/usage.json"
        data = read(path)
        if target == "budget":
            data["dispatch_limit"] += 1
        elif target == "tools":
            data["chat_dispatches"][0]["tools_sha256"] = "0" * 64
        else:
            data["reasoning_effort"] = "high"
    elif target in {"parent", "anchor"}:
        path = case / "guided/protocol.json"
        data = read(path)
        data["draft_conversation" if target == "parent" else "draft_sha256"] = "0" * 32
    elif target == "repair":
        path = case / "draft/draft-quality.json"
        data = read(path)
        data["extra_dispatches"] += 1
    else:
        path = tmp_path / "comparison.json"
        data = read(path)
        del data["branches"]["oracle"]
    path.write_text(json.dumps(data))
    report = audit_experiment(tmp_path)
    assert report["status"] == "insufficient_evidence" and report["evidence_gaps"]


@pytest.mark.skipif(os.getenv("EVALIUM_DOCKER_TESTS") != "1", reason="Opt-in Docker integration")
@pytest.mark.parametrize("matrix", [False, True])
def test_shared_plan_survives_real_screening_selection_and_audit(tmp_path, matrix):
    from evalium.config.matrix import WriterMatrix
    from evalium.benchmark import score_forks
    from evalium.execution.sandbox import Sandbox
    from evalium.leakage import audit_experiment
    from evalium.repository.case import Instance, prepare

    root = Path(__file__).resolve().parents[1]
    instance = Instance.load("psf__requests-1142")
    source = (root / "examples/requests-1142/test_bodyless_get.py").read_text()
    plan = dict(location="requests/models.py", cause="Length set unconditionally",
                trigger="Prepare a bodyless GET", references=[],
                behavior="Per the issue, omit Content-Length", assertions="Header absent")
    actions = [("ready_to_write_test", plan)] + [
        ("submit_test", {"behavior": "Omit Content-Length for GET", "source": source}),
        ("finish", {"message": "done"}),
    ] * 2
    study, output = None, tmp_path
    if matrix:
        study = WriterMatrix(calls_per_stage=4, reuse_common_stages=True,
                             variants=[dict(label=name, writer_profile=name) for name in ORDER[:2]])
        output = tmp_path / "variants"
    with prepare(root / ".evalium-cache", instance) as case:
        sandbox = Sandbox(case, "evalium-dev:py39-pytest835")
        histories, requests = _generate(sandbox, tmp_path, actions, 4, ORDER[:2], manifest=study)
        assert len(requests) == 5
        for name, history in histories.items():
            row, = score_forks(sandbox, "gpt-4o-mini", output / name, {"instance": instance.instance_id},
                               ["guided"], history, matched=True, contrast=False, refinement_protocol="matched",
                               writer_interventions=PROFILES[name])
            assert row["behavioral_candidate"] and row["p2p"]

    # A fixture marker exercises post-generation scanning without opening a held-out test.
    (tmp_path / "developer").mkdir()
    (tmp_path / "developer/comparison.json").write_text(json.dumps([
        {"instance": instance.instance_id, "developer_tests": ["tests/test_hidden.py::test_secret"]}]))
    audit = audit_experiment(tmp_path)
    assert audit["status"] == "clean", audit["evidence_gaps"]
    (output / ORDER[0] / "guided/selected.py").write_text("different candidate")
    assert audit_experiment(tmp_path)["status"] == "insufficient_evidence"
