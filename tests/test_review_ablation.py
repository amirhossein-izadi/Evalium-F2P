from types import SimpleNamespace

import pytest

from evalium.benchmark import generation_arms
from evalium.generation import contract_probe
from evalium.generation.hardening import guided_promotion, route_review
from evalium.generation.request_policy import chat_purpose

FLAGS = ("adaptive_hardening", "hardening_v2", "contract_hardening",
         "compact_review", "paired_hardening", "guided_fallback")


def test_ablation_has_a_real_hardening_control():
    arms = generation_arms(judge=True, refinement_protocol="hardening", writer_interventions=FLAGS)
    assert arms == ["baseline", "guided", "judge", "hardening_control"]
    assert route_review("review_gap", "judge", FLAGS) == "review_gap"
    assert route_review("review_gap", "hardening_control", FLAGS) == "unreviewed_gap"
    for flag in ("guided_fallback", "paired_hardening", "compact_review"):
        with pytest.raises(ValueError):
            generation_arms(judge=True, refinement_protocol="hardening", writer_interventions=[flag])


@pytest.mark.parametrize("reason", ["all_detected", "no_rivals", "no_confirmed_gap"])
def test_both_arms_route_to_guided_only_when_enabled(reason):
    for arm in ("judge", "hardening_control"):
        assert route_review(reason, arm, FLAGS) == "guided_fallback"
        assert route_review(reason, arm, ()) == reason
        assert route_review("repair_reference", arm, FLAGS) == "repair_reference"


def test_guided_uses_ties_without_losing_training_detections():
    old = dict(artifact="a", sha256="a", reference_eligible=True, outcomes={"x": "rejected"})
    new = dict(old, artifact="b", sha256="b")
    screens = [dict(s, behavioral_candidate=True, observations=[
        dict(revision="head", status="passed", changed_lines={"code.py": {"eligible": [1, 2], "hit": [1]}})
    ]) for s in [old, new]]
    assert guided_promotion(old, new, screens)["promoted"]
    assert not guided_promotion(old, dict(new, reference_eligible=False), screens)["promoted"]
    for status in ["accepted", "inconclusive"]:
        assert not guided_promotion(old, dict(new, outcomes={"x": status}), screens)["promoted"]
    head = screens[1]["observations"][0]
    head["test_body_changed_lines"] = head["changed_lines"]
    assert not guided_promotion(old, new, screens)["promoted"]
    del head["test_body_changed_lines"]
    head["changed_lines"]["code.py"]["hit"] = [2]
    assert not guided_promotion(old, new, screens)["promoted"]


@pytest.mark.parametrize("supported,explicit,effort", [(True, None, "low"), (False, None, None),
                                                      (True, "none", "none"), (True, "high", "high")])
def test_review_effort_does_not_change_writer(monkeypatch, supported, explicit, effort):
    provider = SimpleNamespace(supports_low_effort=supported, writer_thinking="default")
    llm = SimpleNamespace(reasoning_effort=explicit, _no_provider_reasoning=False, _dispatches=[])
    def observe(*args, compact):
        assert compact and llm.reasoning_effort == effort
        return {"status": "abstain"}
    monkeypatch.setattr(contract_probe, "review_training", observe)
    result = contract_probe.economical_review(llm, provider, None, None)
    assert result["effort"] == effort and llm.reasoning_effort == explicit
    assert chat_purpose({"tools": [{"function": {"name": "record_challenge"}}]}) == "reviewer"
    def timeout(*args, **kwargs):
        raise TimeoutError
    monkeypatch.setattr(contract_probe, "review_training", timeout)
    with pytest.raises(TimeoutError):
        contract_probe.economical_review(llm, provider, None, None)
    assert llm.reasoning_effort == explicit


def test_compact_schema_removes_constant_without_permitting_another_change():
    from pydantic import ValidationError

    tool, = contract_probe.RecordChallengeTool.create(compact=True)
    schema = tool.action_type.model_json_schema()
    assert "change" not in schema["$defs"]["CompactGap"]["properties"]
    assert "change" in contract_probe.TrainingGap.model_json_schema()["required"]
    gap = dict(evidence_line=1, draft_line=1, input="reverse", allowed_variation="either",
               predicate="actual == 1", oracle="semantic", edit=1, region="changed",
               preserve="existing check", non_assertion="ordering", probe="content")
    assert contract_probe.CompactGap.model_validate(gap).change == "add_case"
    with pytest.raises(ValidationError):
        contract_probe.CompactGap.model_validate(dict(gap, change="relax_oracle"))
