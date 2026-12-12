import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evalium.artifacts import write_json
from evalium.benchmark import generation_arms, run_paired
from evalium.case import sha
from evalium.evaluation import verdict
from evalium.generation.behavioral_selection import POLICY, replay_selection, select_with_evidence
from evalium.generation.prompts import prompt_manifest
from evalium.generation.training_edits import training_rivals
from evalium.leakage.selection import verify_selection_replays
from evalium.sandbox import reference_verdict


def candidate(directory, n, hits=(1,)):
    name = f"candidate-{n}.py"
    data = f"assert f({n}) == {n}".encode()
    (directory / name).write_bytes(data)
    base = dict(revision="base", status="assertion_failure", test="test_x", exception="AssertionError",
                detail="AssertionError: value", in_test_body=True)
    head = dict(revision="head", status="passed", test="test_x",
                changed_lines={"code.py": {"eligible": [1, 2], "hit": list(hits)}},
                changed_branches={"code.py": {"eligible": [], "hit": []}})
    return dict(behavior=f"test {n}", artifact=name, sha256=sha(data), **reference_verdict([base, head]*2, None))


@pytest.fixture
def box(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    (base / "code.py").write_text("def f(s, n):\n    return s\n")
    (head / "code.py").write_text('def f(s, n):\n    return s.replace("ü", "a") if n > 0 else s\n')
    task = SimpleNamespace(base=base, head=head)
    return SimpleNamespace(case=task, changed={"code.py": [2]}, observe=lambda *a: {
        "revision": "head", "status": "passed", "panel": {"status": "passed"}})


@contextmanager
def challenges(old=("accepted", "rejected"), new=("rejected", "rejected")):
    @contextmanager
    def worker(box, rival):
        def observe(side, source, mode="candidate"):
            if mode == "panel":
                return {"revision": side, "status": "passed"}
            vector = old if b"f(1)" in source else new
            status = vector[0 if "limit" in rival.change else 1]
            return dict(revision=side, test="test_x", in_test_body=True, exception="AssertionError",
                        detail="AssertionError: unexpected", status={"accepted": "passed", "rejected": "assertion_failure",
                                                                  "unknown": "timeout"}[status])
        yield SimpleNamespace(observe=observe)
    with patch("evalium.generation.hardening.variant_worker", worker):
        yield


@pytest.mark.parametrize("new,hits,reason,win", [
    (("rejected", "rejected"), (1,), "new_detection_without_loss", True),
    (("rejected", "accepted"), (1, 2), "lost_detection", False),
    (("unknown", "rejected"), (1, 2), "inconclusive_training_evidence", False),
    (("accepted", "rejected"), (1,), "no_demonstrated_gain", False),
    (("accepted", "rejected"), (1, 2), "behavioral_flip_with_additional_changed_lines", True),
    (("rejected", "rejected"), (2,), "coverage_loss_or_unmeasured", False),
])
def test_selection_and_audit(box, tmp_path, new, hits, reason, win):
    rows = [candidate(tmp_path, 1), candidate(tmp_path, 2, hits)]
    with challenges(new=new):
        approved, why, ledger = select_with_evidence(box, tmp_path, rows)
    assert approved[-1] == rows[int(win)]
    assert ledger["decisions"][0]["reason"] == reason
    assert replay_selection(tmp_path, rows, ledger, None) == (approved, why)


@pytest.mark.parametrize("corrupt", ["calls", "controls", "decision", "source", "fingerprint", "eligibility"])
def test_incomplete_selection_evidence_is_not_auditable(box, tmp_path, corrupt):
    rows = [candidate(tmp_path, 1), candidate(tmp_path, 2)]
    with challenges():
        _, _, ledger = select_with_evidence(box, tmp_path, rows)
    measurement = ledger["measurements"][rows[1]["sha256"]]
    calls = next(iter(measurement["observations"].values()))
    if corrupt == "calls":
        calls.pop()
    elif corrupt == "controls":
        ledger["controls"].clear()
    elif corrupt == "decision":
        ledger["decisions"].clear()
    elif corrupt == "source":
        (tmp_path / rows[0]["artifact"]).write_text("pass")
    elif corrupt == "fingerprint":
        calls[0]["detail"] = "AssertionError: changed"
    else:
        rows[1]["behavioral_candidate"] = False
    with pytest.raises(ValueError):
        replay_selection(tmp_path, rows, ledger, None)


def test_automatic_training_edits_do_not_need_evaluator_data(box):
    edits = list(training_rivals(box).values())
    assert len(edits) == 2
    assert b', 1)' in edits[0].content
    assert b'n >= 0' in edits[1].content
    box.changed = {"code.py": [1]}
    assert not any("limit" in e.change or "boundary" in e.change for e in training_rivals(box).values())


def test_singleton_and_duplicate_skip_all_extra_execution(tmp_path):
    row = candidate(tmp_path, 1)
    with patch("evalium.generation.behavioral_selection.training_rivals") as factory:
        for options in ([row], [row, row]):
            chain, _, ledger = select_with_evidence(None, tmp_path, options)
            assert chain == [row] and ledger["measurements"] == {}
    factory.assert_not_called()


def test_protocol_is_explicit_and_incompatible_with_skip():
    for kwargs in ({"judge": True}, {"contrast": True}, {"refinement_protocol": "matched"}):
        with pytest.raises(ValueError):
            generation_arms(writer_interventions=[POLICY], **kwargs)
    with pytest.raises(ValueError):
        generation_arms(writer_interventions=[POLICY, "skip_saturated"])
    assert "selection_sha256" not in prompt_manifest("testing")
    assert "training_edits.py" in prompt_manifest("testing", writer_interventions=[POLICY])["selection_sha256"]


@pytest.mark.parametrize("fallback", [True, False])
def test_paired_run_and_audit_use_the_same_selection(box, tmp_path, fallback):
    def generate(*args, **kwargs):
        assert kwargs["writer_interventions"] == [POLICY]
        result = {}
        (tmp_path / "draft").mkdir()
        write_json(tmp_path / "draft/usage.json", {"calls": [], "estimated_cost_usd_without_cache_discount": 0})
        for arm in ("baseline", "guided"):
            stage = tmp_path / arm
            stage.mkdir()
            result[arm] = [candidate(stage, i) for i in (1, 2)]
            write_json(stage / "protocol.json", {"writer_interventions": [POLICY],
                                               "uncovered_changed_lines_shown": []})
        return result

    def final(box, data, audit):
        passed = not fallback or b"f(1)" in data
        events = candidate(tmp_path, 1)["observations"][:2] * 3
        result = reference_verdict(events, None)
        result["p2p"] = {"passed": passed, "baseline": [dict(status="passed", revision=r) for r in ("base", "head")],
                         "with_candidate": dict(status="passed", revision="head",
                                                panel={"status": "passed" if passed else "error"})}
        return {**result, "verdict": verdict(result), "changed_coverage": {}}

    with challenges(), patch("evalium.agent.generate_pair", side_effect=generate), \
            patch("evalium.generation.final_selection.final_score", side_effect=final):
        rows = run_paired(box, SimpleNamespace(model="model"), tmp_path, {"instance": "fixture"},
                          writer_interventions=[POLICY])
    for row in rows:
        stage = tmp_path / row["arm"]
        report = json.loads((stage / "report.json").read_bytes())
        assert report["generation"]["selected"] == ("candidate-1.py" if fallback else "candidate-2.py")
        options = [candidate(stage, i) for i in (1, 2)]
        verify_selection_replays(stage, options, enabled=True, behavioral=True, expected_preference=False)
        report.pop("behavioral_selection")
        write_json(stage / "report.json", report)
        with pytest.raises(ValueError):
            verify_selection_replays(stage, options, enabled=True, behavioral=True, expected_preference=False)


def test_no_scope_switch_or_timeout_promotion(box, tmp_path):
    rows = [candidate(tmp_path, 1), candidate(tmp_path, 2)]
    original = box.observe
    box.observe = lambda *a: {"revision": "head", "status": "timeout"} if b"f(1)" in a[1] else original(*a)
    with challenges():
        chain, _, ledger = select_with_evidence(box, tmp_path, rows)
    assert chain == rows[:1]
    assert ledger["decisions"][0]["reason"] == "joint_execution_unavailable"
    for head in rows[0]["observations"][1::2]:
        head.update(test_body_changed_lines=head["changed_lines"], test_body_changed_branches=head["changed_branches"])
    with patch("evalium.generation.behavioral_selection.training_rivals") as create:
        chain, _, ledger = select_with_evidence(box, tmp_path, rows)
        create.assert_not_called()
    assert chain == rows[:1]


def test_hardening_audit_rejects_dropped_rival_even_when_outcome_is_removed_too(tmp_path, box):
    from evalium.generation.hardening import Hardening
    from evalium.leakage.inventory import _hardening_errors

    draft = candidate(tmp_path, 1)
    engine = Hardening(box, tmp_path, rivals=training_rivals(box))
    with challenges():
        row = engine.measure(draft)
    ledger = {"protocol": "public-rivals-no-loss-v1", "attempts": [row], "controls": engine.controls,
              "offered_edits": [edit.describe() for edit in engine.rivals.values()],
              "selected": draft["artifact"], "selected_sha256": draft["sha256"]}
    write_json(tmp_path / "screening.json", [draft])
    (tmp_path / "selected.py").write_bytes((tmp_path / draft["artifact"]).read_bytes())

    def errors():
        write_json(tmp_path / "report.json", {"hardening": ledger, "candidate_sha256": draft["sha256"],
                                              "generation": {"selected": draft["artifact"]}})
        write_json(tmp_path / "hardening.json", ledger)
        return _hardening_errors(tmp_path)

    assert not errors()
    key = next(iter(row["observations"]))
    del row["observations"][key], row["outcomes"][key]
    assert errors()


def test_training_filters_broken_undos_before_spending_edit_slots(box):
    base, head = box.case.base, box.case.head
    (base / "code.py").write_text("class Price:\n    pass\n\nx = 0\n")
    (head / "code.py").write_text(
        "from decimal import Decimal as Money\nclass Price:\n    pass\n"
        "    def total(self):\n        return Money(1)\n\nx = 1\n"
    )
    (head / "consumer.py").write_text("def read(price):\n    return price.total()\n")
    box.changed = {"code.py": [1, 4, 5, 7], "consumer.py": [2]}
    exclusions = []
    rivals = training_rivals(box, exclusions=exclusions)
    assert {risk["reason"] for item in exclusions for risk in item["risks"]} == {
        "module_binding_removed", "removed_method_with_changed_caller"
    }
    assert len(rivals) == 1
    assert next(iter(rivals.values())).content.endswith(b"x = 0\n")


def test_binding_filter_respects_shadowing_and_unchanged_callers(box):
    import ast
    from evalium.generation.edit_bindings import EditChecks

    code = "import other as value\nclass Price:\n    def total(self): return 0\n"
    (box.case.head / "code.py").write_text(code)
    (box.case.head / "consumer.py").write_text("def f(x): return x.total()\n")
    box.changed["consumer.py"] = [2]
    checks = EditChecks(box)
    for src in ("def f(value): return value", "def f(): return [value for value in range(2)]",
                "def f():\n    import local as value\n    return value"):
        assert not list(checks.risks("code.py", ast.parse(src)))
