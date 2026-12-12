import pytest

from evalium.experiment.judge_calibration import score_forecasts, summarize


def observation(pr, prob, *, decision="accepted", gap=False, own=False, measured=True):
    return {"instance": pr, "decision": decision, "self_review": own, "probability": prob,
            "vector": {"a": "accepted" if gap else "rejected"} if measured else {},
            "survivors": ["a"] if gap else [], "false_rejections": []}


def test_cross_judge_distinguishes_relevance_from_risk_and_abstention():
    rows = [observation("one", .75, gap=True), observation("one", .25, gap=True, decision="rejected"),
            observation("two", None, decision="pending"), observation("three", .5),
            observation("one", 0, gap=True, own=True), observation("one", .9, measured=False)]
    r = summarize(rows)
    assert r["excluded_self_reviews"] == 1 and r["other_model_prs"] == 3
    assert r["measurable"]["count"] == 4 and r["decisive"]["count"] == 3
    assert r["survivor_among_accepted"]["rate"] == .5
    assert r["discordant_same_vector_groups"]["rate"] == 1
    f = r["survival_forecast"]
    assert f["available"]["count"] == 3 and f["available"]["total"] == 4
    assert f["brier"] == pytest.approx((.25 ** 2 + .75 ** 2 + .5 ** 2) / 3)
    assert f["recall"]["rate"] == .5 and f["false_positives"] == 1
    assert f["precision"]["rate"] == .5


def test_no_denominator_and_no_cross_pr_equivalence():
    r = summarize([observation("a", None), observation("b", None, decision="rejected")])
    assert r["discordant_same_vector_groups"]["rate"] is None
    assert r["rejected_among_measured_weak"]["rate"] is None
    assert r["survival_forecast"]["brier"] is None
    assert r["survival_forecast"]["precision"]["rate"] is None


@pytest.mark.parametrize("p", [True, -1, 1.1, float("nan"), "0.75"])
def test_disallow_corrupt_forecast(p):
    with pytest.raises(ValueError):
        score_forecasts([observation("one", p)])


def test_forecast_does_not_change_semantic_decision():
    from evalium.semantic_judge import ForecastAction, parse_rating, parse_forecast

    row = dict(relation="direct", expectation_basis="issue", failure_cause="intended_behavior",
               behaviors=["example"], rationale="Checks a named behavior", confidence=.9)
    extra = dict(survival_probability=.95, forecast_reason="Misses another valid input.")
    assert ForecastAction.model_validate({**row, **extra}).survival_probability == .95
    assert parse_rating(row) == parse_rating({**row, **extra})
    assert parse_forecast({**row, **extra, "summary": "extra"})["forecast"]["probability"] == .95
    assert parse_forecast(row)["forecast"] is None


def test_forecast_runs_blind_once_per_item_and_cannot_resume_as_plain(tmp_path):
    from unittest.mock import Mock, patch

    from evalium.semantic_judge import judge_experiment

    packet = {"problems": {"case": {"issue": "Reject missing inputs", "production_diff": "+ if x is None"}},
              "items": {"item": {"instance": "case", "source": "def test_writer_secret(): assert check(None)",
                                 "base_failure": {"exception": "AssertionError"}}}}
    provider = Mock(model="reviewer", pricing={}, token_rate=lambda _: 0)
    vote = dict(relation="direct", expectation_basis="issue", failure_cause="intended_behavior",
                confidence=.99, rationale="Checks missing inputs", behaviors=["missing"], summary="SDK extra",
                survival_probability=.8, forecast_reason="Input is distinct from empty string.")
    with patch("evalium.semantic_judge.validated_packet", return_value=(packet, {"packet_id": "id"})), \
         patch("evalium.semantic_judge.build_checklist", return_value=dict(status="ok", scenarios=[], blind_expected="x")), \
         patch("evalium.semantic_judge.create_model", return_value=Mock(metrics=None, _dispatches=[])), \
         patch("evalium.semantic_judge._call", return_value=(vote, None)) as call:
        for i in range(2):
            report = judge_experiment(tmp_path, provider, forecast=True)
            assert report["reused_checkpoints"] == i * 2
            assert report["details"]["item"]["forecast"]["probability"] == .8
            assert report["accepted"] == 1
        call.assert_called_once()
        _, prompt, payload, tool = call.call_args.args
        assert tool.name == "record_forecast" and tool.name in prompt
        assert "test_writer_secret" not in str(payload) and "panel" not in payload
        with pytest.raises(ValueError, match="checkpoint mismatch"):
            judge_experiment(tmp_path, provider)


def test_refuse_ballot_from_another_judge(tmp_path):
    import json
    from evalium.experiment.judge_calibration import _reviewer

    (tmp_path / "judge-ballot.json").write_text(json.dumps({"packet_id": "k", "reviewer": "x", "ratings": {}}))
    meta = {"packet_id": "k", "reviewer": "y", "details": {}, "model": "separate"}
    (tmp_path / "judge-report.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata"):
        _reviewer(None, None, {}, [], tmp_path, {"items": {}}, {"packet_id": "k"})
    meta.update(reviewer="x", ballot_sha256="changed")
    (tmp_path / "judge-report.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="digest"):
        _reviewer(None, None, {}, [], tmp_path, {"items": {}}, {"packet_id": "k"})
