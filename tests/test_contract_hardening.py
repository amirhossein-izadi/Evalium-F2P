"""Pre-freeze disagreement must be executable. Held-out disagreement stays unresolved."""
import json

import pytest

from evalium.case import sha
from evalium.discrimination.outcomes import witness_relation
from evalium.generation.contract_probe import (
    TrainingGap, executable_predicate, probe_status, verified_feedback,
)
from evalium.generation.contract_review import parse_contract
from evalium.generation.prompts.rendering import prompt_manifest

PROBE = """import unittest
class Check(unittest.TestCase):
    def test_case(self):
        actual = distance(y, x)
        assert actual == 2
"""
PASS = {"test": "test_case", "status": "passed", "revision": "head"}
FAIL = {**PASS, "test_line": 5, "status": "assertion_failure", "exception": "AssertionError",
        "in_test_body": True, "detail": "AssertionError: incorrect distance"}


def suggestion():
    fields = dict(change="add_case", evidence_line=1, draft_line=4, input="reverse inputs",
                  allowed_variation="two equivalent numeric types", predicate="actual == 2",
                  oracle="semantic", region="preserved", edit=1, non_assertion="representation",
                  preserve="distance from x to y", probe=PROBE)
    review = parse_contract(json.dumps(dict(gap=fields)), ["Distance is symmetric."], PROBE, TrainingGap)
    assert review["status"] == "gap"
    obs = [dict(PASS, revision="base"), PASS] * 2
    review["proof"] = dict(draft_sha256="d", probe_sha256=sha(review["probe"].encode()), rival_id="one",
                           reference=dict(behavioral_candidate=False, observations=obs),
                           joint=dict(PASS, panel={"status": "passed"}), runs=[FAIL]*2)
    return review, dict(sha256="d", outcomes={"one": "accepted"})


def test_contract_requires_an_executed_counterexample_and_bound_source():
    review, first = suggestion()
    assert probe_status(review, first) == "confirmed"
    review["status"] = "confirmed"
    assert PROBE.strip() in json.loads(verified_feedback(review).splitlines()[-1])["probe"]
    review["proof"]["runs"] = [dict(FAIL, test_line=2)] * 2
    assert probe_status(review, first) == "different_assertion"
    review["proof"]["runs"] = [PASS, FAIL]
    assert probe_status(review, first) == "inconclusive"
    review["proof"]["runs"] = [PASS, PASS]
    assert probe_status(review, first) == "agreed"
    review["proof"]["probe_sha256"] = "wrong"
    assert probe_status(review, first) == "invalid_probe"


def test_region_and_joint_are_checked_separately():
    review, first = suggestion()
    review["region"] = "changed"
    assert probe_status(review, first) == "unsupported_change"
    ref = review["proof"]["reference"]
    ref.update(behavioral_candidate=True, observations=[dict(FAIL, revision="base"), PASS]*2)
    assert probe_status(review, first) == "confirmed"
    review["region"] = "preserved"
    assert probe_status(review, first) == "unsupported_preservation"
    review["region"] = "changed"
    review["proof"]["joint"]["panel"]["status"] = "error"
    assert probe_status(review, first) == "joint_failed"
    assert not verified_feedback(dict(review, status="joint_failed"))


@pytest.mark.parametrize("expr", ["True", "actual == 3", "actual +", "other == 2"])
def test_predicate_cannot_be_detached_from_the_probe(expr):
    assert not executable_predicate(PROBE, expr)


def test_public_review_has_a_separate_manifest():
    p = prompt_manifest("testing", "hardening", True, writer_interventions=["contract_hardening"])
    assert "contract_challenge.md" in p["asset_sha256"]
    assert "generation/contract_probe.py" in p["contract_hardening_sha256"]
    assert "contract_hardening_sha256" not in prompt_manifest("testing", "hardening", True)


def test_asymmetric_evidence_is_disputed_in_either_order():
    assert witness_relation("rejected", "accepted") == witness_relation("accepted", "rejected") == "disputed"
    assert witness_relation("inconclusive", "rejected") == "inconclusive"


@pytest.mark.parametrize("reverse", [False, True])
def test_disagreement_receives_no_credit_but_retains_frozen_diagnostic(reverse):
    from copy import deepcopy
    from evalium.discrimination.scoring import score_panel

    ref = dict(observations=[PASS], behavioral_candidate=True, p2p={"passed": True})
    other = {**ref, "observations": [dict(PASS, test="confirmation")]}
    first, second = (PASS, FAIL) if reverse else (FAIL, PASS)
    v = dict(id="fault", status="calibrated", role="partial_fix",
             preexisting_panel=dict(status="passed"), witness=[first]*3,
             confirmation=[dict(second, test="confirmation")]*3)
    control = dict(v, id="valid", role="accepted_control", witness=[PASS]*3,
                   confirmation=[dict(PASS, test="confirmation")]*3)
    candidate = dict(instance="pr", reference=ref, variants={"fault": {"observations": [FAIL]*3}})
    result = score_panel(dict(instance="pr", variants=[v, control], candidates=[candidate],
                              witness_reference=ref, confirmation_reference=other,
                              confirmation_sha256="a"*64))
    assert result["status"] == "incomplete_panel"
    assert result["disputed_ids"] == ["fault"]
    assert candidate["variants"]["fault"]["disputed_replay"] == "rejected"
    assert candidate["variants"]["fault"]["outcome"] == "unmeasured"
    assert candidate["validation_profile"]["joint_validation"] is None
    assert candidate["partial_fix_outcomes"]["unmeasured"] == 1
    assert score_panel(deepcopy(result)) == result
    archived = deepcopy(result)
    archived["variants"][0].update(status="calibration_failed", calibration_reason="confirmation_accepted")
    assert score_panel(archived)["disputed_ids"] == ["fault"]
    v["confirmation"] = []
    assert score_panel(result)["disputed_ids"] == []
    assert "disputed_replay" not in candidate["variants"]["fault"]


def test_training_reviewer_sees_survivors_only_and_verifies_probe(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from evalium.generation import contract_probe as cp
    from evalium.generation.review_probes import Rival

    (tmp_path / "core.py").write_text("value = x + y\n")
    rival = Rival("core.py", 1, "omit argument", b"value = x\n")
    key = rival.describe()["id"]
    review, first = suggestion()
    proof = review.pop("proof")
    first["outcomes"] = {key: "accepted", "hidden": "rejected"}
    case = SimpleNamespace(head=tmp_path, instance=SimpleNamespace(issue="distance"), patch="diff")
    box = SimpleNamespace(case=case, verify=lambda *a, **k: proof["reference"],
                          observe=lambda *a: proof["joint"])
    engine = SimpleNamespace(sandbox=box, rows=[first], rivals={key: rival, "hidden": rival})
    worker = SimpleNamespace(observe=lambda *a: FAIL)
    monkeypatch.setattr(cp, "variant_worker", lambda *a: nullcontext(worker))

    def suggest(*args, **kwargs):
        edit, = kwargs["rivals"]
        assert edit["id"] == key and "+value = x" in edit["difference_from_fixed"]
        return review

    monkeypatch.setattr(cp, "review_draft", suggest)
    result = cp.review_training(None, engine, SimpleNamespace(source=b"draft"))
    assert result["status"] == "confirmed"
    assert result["survivors"] == [key]
    assert cp.verified_feedback(result)


@pytest.mark.parametrize(("setup", "valid"), [
    ("with workspace():\n            actual = distance(y, x)", True),
    ("try:\n            actual: int = distance(y, x)\n        finally:\n            cleanup()", True),
    ("def helper():\n            actual = distance(y, x)", False),
    ("class Nested:\n            actual = distance(y, x)", False),
    ("actual: int", False),
])
def test_probe_assignment_respects_method_scope(setup, valid):
    source = PROBE.replace("actual = distance(y, x)", setup)
    assert executable_predicate(source, "actual == 2") is valid
