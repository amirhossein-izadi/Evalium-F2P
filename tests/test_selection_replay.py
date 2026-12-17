from unittest.mock import patch

import pytest

from evalium.artifacts import write_json
from evalium.case import Instance, sha
from evalium.experiment.selection_replay import compare_selections
from evalium.sandbox import reference_verdict
from evalium.study import freeze


def _observations(hits, repeats):
    base = {"revision": "base", "status": "assertion_failure", "exception": "AssertionError",
            "test": "test_case", "detail": "AssertionError: incorrect result", "in_test_body": True}
    head = {"revision": "head", "status": "passed", "test": "test_case",
            "test_body_changed_lines": {"product.py": {"eligible": [2, 3], "hit": hits}}}
    return [base, head] * repeats


def _score(hits):
    observations = _observations(hits, 3)
    score = reference_verdict(observations, None)
    score["p2p"] = {"passed": True,
                    "baseline": [{"revision": side, "status": "passed"} for side in ("base", "head")],
                    "with_candidate": {**observations[-1], "panel": {"status": "passed"}}}
    return score


@pytest.fixture
def matched(tmp_path, request):
    successful = getattr(request, "param", True)
    instance = Instance.load("psf__requests-1142")
    case = tmp_path / "models" / "m" / instance.instance_id
    sources = [b"def test_case(): assert actual() == 1\n", b"def test_case(): assert actual() == 2\n"]
    write_json(tmp_path / "experiment.json", {
        "models": [{"label": "m", "model": "writer"}], "instances": [case.name],
        "refinement_protocol": "matched", "contrast": "off", "judge": False,
    })
    rows = []
    for index, (data, hits) in enumerate(zip(sources, ([2, 3], [3]), strict=True), 1):
        observations = _observations(hits, 2)
        if not successful:
            observations = [{**o, "status": "passed"} for o in observations]
        rows.append({"artifact": f"candidate-{index}.py", "sha256": sha(data),
                     **reference_verdict(observations, None)})
    draft = case / "draft"
    draft.mkdir(parents=True)
    (draft / rows[0]["artifact"]).write_bytes(sources[0])
    write_json(draft / "screening.json", rows[:1])
    runs = []
    stages = []
    for arm, attempts in (("baseline", rows), ("guided", rows[:1])):
        stage = case / arm
        stage.mkdir()
        for row, data in zip(attempts, sources):
            (stage / row["artifact"]).write_bytes(data)
        write_json(stage / "screening.json", attempts)
        selected = attempts[0] if successful else attempts[-1]
        (stage / "selected.py").write_bytes((stage / selected["artifact"]).read_bytes())
        protocol = {"arm": arm, "draft_sha256": rows[0]["sha256"],
                    "common_coverage_targets": {"lines": {"targets": []}, "branches": {"targets": []}},
                    "uncovered_changed_lines_shown": [], "uncovered_changed_branches_shown": []}
        write_json(stage / "protocol.json", protocol)
        write_json(stage / "report.json", {
            "instance": case.name, "base_commit": instance.base_commit, "patch_sha256": instance.patch_sha256,
            "candidate_sha256": selected["sha256"], "score": _score([2, 3]),
            "generation": {"arm": arm, "model": "writer", "guided": arm == "guided", "protocol": protocol,
                           "selected": selected["artifact"],
                           "selection_reason": "first_behavioral_flip" if successful else "last_unsuccessful",
                           "prefer_revision_on_equal_coverage": True},
        })
        runs.append({"arm": arm, "status": "evaluated", "candidate_sha256": selected["sha256"]})
        stages.append(stage)
    write_json(case / "result.json", {"instance": case.name, "runs": runs})
    freeze(stages, tmp_path / "frozen")
    return case, sources


def test_different_blind_selection_is_replayed_and_shared_draft_is_measured_once(tmp_path, matched):
    _, sources = matched
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with patch("evalium.experiment.selection_replay._replay", side_effect=[_score([2, 3]), _score([3])]) as replay:
        row, = compare_selections(tmp_path, tmp_path / "cache", replay_draft=True)["rows"]
    assert replay.call_count == 2
    assert [c.args[2] for c in replay.call_args_list] == sources
    baseline, guided = (row["arms"][arm] for arm in ("baseline", "guided"))
    assert baseline["status"] == "different_replayed" and baseline["blind_passed"]
    assert baseline["coverage"]["test_body_changed_lines"] == {
        "eligible": 2, "shared": 1, "blind_only": 0, "official_only": 1,
    }
    assert guided["status"] == "same_selection" and guided["blind_passed"]
    assert row["draft_replay"]["sha256"] == sha(sources[0])
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("matched", [False], indirect=True)
def test_last_unsuccessful_keeps_independent_final_verdict(tmp_path, matched):
    _, sources = matched
    row, = compare_selections(tmp_path, tmp_path / "cache")["rows"]
    arm = row["arms"]["baseline"]
    assert arm["blind_sha256"] == sha(sources[-1])
    assert arm["has_behavioral_screen"] is False
    assert arm["status"] == "same_selection"
    assert arm["blind_passed"] is arm["official_passed"] is True


@pytest.mark.parametrize("mutation,error", [
    ("alternate", "changed or duplicate screened candidate"),
    ("draft", "Anchor absent from draft ledger"),
    ("protocol", "Unbound refinement history"),
])
def test_tampered_fork_history_is_rejected_before_replay(tmp_path, matched, mutation, error):
    case, _ = matched
    file = {"alternate": "baseline/candidate-2.py", "draft": "draft/screening.json",
            "protocol": "baseline/protocol.json"}[mutation]
    (case / file).write_text("[]" if mutation == "draft" else "{}")
    with patch("evalium.experiment.selection_replay._replay") as replay, pytest.raises(ValueError, match=error):
        compare_selections(tmp_path, tmp_path / "cache")
    replay.assert_not_called()


def test_completed_no_candidate_run_preserves_missing_assignments(tmp_path):
    case = tmp_path / "models" / "m" / "example"
    case.mkdir(parents=True)
    write_json(case / "result.json", {"instance": case.name, "runs": []})
    write_json(tmp_path / "experiment.json", {
        "models": [{"label": "m", "model": "writer"}], "instances": [case.name],
        "refinement_protocol": "matched", "contrast": "off", "judge": False,
    })
    write_json(tmp_path / "results.json", {"stage": "no_candidates"})
    result = compare_selections(tmp_path, tmp_path / "cache")
    assert result["freeze_sha256"] is None
    assert result["rows"] == [{
        "model": "m", "instance": "example", "draft_replay": None,
        "arms": {"baseline": {"status": "not_frozen"}, "guided": {"status": "not_frozen"}},
    }]
