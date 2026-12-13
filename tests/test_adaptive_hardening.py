import json
from types import SimpleNamespace

import pytest

from evalium.benchmark import generation_arms
from evalium.case import sha
from evalium.generation.hardening import review_policy
from evalium.generation.refinement import RefinementSettings, SharedDraft, refine_arm
from evalium.leakage.inventory import verify_adaptive


@pytest.mark.parametrize("eligible,outcome,expected", [
    (False, None, "repair_reference"), (True, None, "no_rivals"),
    (True, "accepted", "review_gap"), (True, "inconclusive", "no_confirmed_gap"),
    (True, "rejected", "all_detected"),
])
def test_adaptive_requires_a_measured_survivor(eligible, outcome, expected):
    controls = {"r": {"status": "passed"}} if outcome else {}
    first = {"reference_eligible": eligible, "outcomes": {"r": outcome} if outcome else {}}
    assert review_policy(first, controls) == expected
    if expected == "all_detected":
        controls["x"] = {"status": "timeout"}
        assert review_policy(first, controls) == "no_confirmed_gap"


def test_no_rivals_preserves_anchor_without_fake_dispatch_or_fork(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="hardening_v2"):
        generation_arms(writer_interventions=["adaptive_hardening"])
    monkeypatch.setattr("evalium.generation.training_edits.training_rivals", lambda *a, **kw: {})
    box = SimpleNamespace(observe=lambda *a: {"status": "passed", "revision": "head", "panel": {"status": "passed"}})
    candidate = {"artifact": "candidate-1.py", "sha256": sha(b"code"), "behavioral_candidate": True,
                 "observations": [{"test": "test"}]}
    root = tmp_path / "draft"
    root.mkdir()
    (root / "screening.json").write_text(json.dumps([candidate]))
    shared = SharedDraft(candidate, "candidate-1.py", b"code", {},
                         {"writer_interventions": ["hardening_v2", "adaptive_hardening"]}, None, [])
    settings = RefinementSettings("hardening", "off", 3, False, None, None)
    stage = tmp_path / "judge"
    assert refine_arm(None, box, SimpleNamespace(model="m"), stage, "judge", shared, settings) == [candidate]
    protocol, usage, ledger = [json.loads((stage / f"{key}.json").read_bytes())
                               for key in ("protocol", "usage", "hardening")]
    assert protocol["adaptive_decision"] == "no_rivals"
    assert usage["dispatch_count"] == 0
    verify_adaptive(stage, protocol, usage, ledger)
    with pytest.raises(ValueError):
        verify_adaptive(stage, protocol, dict(usage, dispatch_count=1), ledger)


def test_ineligible_draft_is_repaired_before_any_append_only_instruction(tmp_path, monkeypatch):
    from evalium.generation import hardening
    from evalium.generation.prompts.rendering import reference_repair_guidance

    sent = []
    writer = SimpleNamespace(_call_limit=2, _dispatches=[])
    branch = SimpleNamespace(send_message=sent.append, agent=SimpleNamespace(llm=writer))
    attempt = {"artifact": "bad.py", "sha256": sha(b"bad"), "behavioral_candidate": False}
    reviewer = SimpleNamespace(attempts=[attempt])
    (tmp_path / "bad.py").write_bytes(b"bad")
    engine = hardening.Hardening(None, tmp_path, rivals={})

    def submit(_):
        writer._dispatches.append(1)
        reviewer.attempts.append(attempt.copy())
        return True

    monkeypatch.setattr(hardening, "run_turn", submit)
    engine.run(branch, reviewer, "repair this", repair_reference=True)
    assert sent == ["repair this", reference_repair_guidance()]
    assert len(engine.rows) == 3
    assert not any(row["reference_eligible"] for row in engine.rows)
