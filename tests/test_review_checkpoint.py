import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evalium.cohort import mark_generation_dispatch
from evalium.experiment.manifest import Experiment
from evalium.experiment.semantic import review_frozen
from evalium.review_checkpoint import ReviewJournal, reservation
from evalium.semantic_judge import judge_experiment


def model():
    return SimpleNamespace(metrics=SimpleNamespace(token_usages=[]), _dispatches=[])


def test_journal_allows_pre_dispatch_retry_and_refuses_unknown_billing(tmp_path):
    journal = ReviewJournal(tmp_path, {"model": "a"}, True)
    llm = model()

    def fail_before():
        raise ValueError("invalid request")

    def fail_after():
        mark_generation_dispatch()
        raise TimeoutError

    with pytest.raises(ValueError):
        journal.execute(llm, "request", fail_before)
    journal = ReviewJournal(tmp_path, {"model": "a"}, True)
    with pytest.raises(TimeoutError):
        journal.execute(llm, "request", fail_after)
    with pytest.raises(ValueError, match="possibly billed"):
        ReviewJournal(tmp_path, {"model": "a"}, True)


def test_preserves_usage_and_rejects_wrong_or_modified_journal(tmp_path):
    journal = ReviewJournal(tmp_path, {"model": "a"}, True)
    llm = model()

    def run():
        mark_generation_dispatch()
        llm._dispatches.append(11)
        llm.metrics.token_usages.append(SimpleNamespace(prompt_tokens=9, completion_tokens=7))
        return {"status": "ok"}

    journal.execute(llm, "item", run)
    resumed = ReviewJournal(tmp_path, {"model": "a"}, True)
    assert resumed.execute(llm, "item", None) == {"status": "ok"}
    assert resumed.usage()["reported_token_totals"]["prompt_tokens"] == 9
    assert resumed.usage()["dispatches"] == 1
    with pytest.raises(ValueError, match="mismatch"):
        ReviewJournal(tmp_path, {"model": "different"}, True)
    path = tmp_path / "judge-checkpoint.json"
    state = json.loads(path.read_bytes())
    state["records"].clear()
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="mismatch"):
        ReviewJournal(tmp_path, {"model": "a"}, True)


def test_judge_validates_reservation_and_recovers_without_dispatch(tmp_path):
    provider = Mock(model="offline", pricing={}, token_rate=lambda _: 0,
                    reserved_dispatch_cost_usd=lambda n: n * 0.01)
    packet = {"problems": {"p": {"issue": "Expected seven.", "production_diff": "patch"}},
              "items": {"a": {"instance": "p", "source": "def test_user(): assert x == 7",
                              "base_failure": {"exception": "AssertionError"}}}}
    checklist = {"status": "ok", "blind_expected": "seven", "scenarios": []}
    vote = dict(relation="direct", expectation_basis="issue", failure_cause="intended_behavior",
                confidence=0.9, behaviors=["seven"], rationale="The issue asks for seven.")
    target = tmp_path / "only-this-reviewer"
    with patch("evalium.semantic_judge.validated_packet", return_value=(packet, {"packet_id": "abc"})), \
            patch("evalium.semantic_judge.build_checklist", return_value=checklist) as build, \
            patch("evalium.semantic_judge._call", return_value=(vote, None)) as call, \
            patch("evalium.semantic_judge.create_model", side_effect=lambda _: model()):
        with pytest.raises(ValueError, match="budget"):
            judge_experiment(tmp_path, provider, budget_usd=0.01, output_dir=target)
        build.assert_not_called()
        for reused in (0, 2):
            summary = judge_experiment(tmp_path, provider, budget_usd=.02, tool_choice="auto", output_dir=target)
            assert summary["accepted"] == 1 and summary["reused_checkpoints"] == reused
        assert call.call_count == build.call_count == 1
        assert call.call_args.kwargs == {"auto": True}
        assert not (tmp_path / "review").exists()
        with pytest.raises(ValueError, match="mismatch"):
            judge_experiment(tmp_path, provider, budget_usd=.02, output_dir=target)


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), -1, 2])
def test_invalid_or_excessive_reservation(rate):
    with pytest.raises(ValueError):
        reservation(Mock(reserved_dispatch_cost_usd=lambda _: rate), 1, 1)


def test_preflights_all_reviewers_before_first_model_call(tmp_path):
    plan = Experiment(version=1, instances=["pr"], models=[dict(label="m", model="writer", budget_usd=1)],
                      semantic_judges=[dict(label=m, model=m, reviewer=m, budget_usd=1) for m in ("a", "b")])
    providers = [Mock(reserved_dispatch_cost_usd=Mock(return_value=cost)) for cost in (0, 2)]
    with patch("evalium.experiment.semantic.validated_packet", return_value=({"problems": {"pr": {}}, "items": {}}, {})), \
            patch("evalium.experiment.semantic.Provider.load", side_effect=providers), \
            patch("evalium.semantic_judge.judge_experiment") as judge:
        with pytest.raises(ValueError, match="budget"):
            review_frozen(plan, tmp_path, None)
        judge.assert_not_called()
