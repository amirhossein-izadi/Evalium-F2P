"""Regression cases for cohort-wide reporting and preregistration."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

from evalium.artifacts import write_json
from evalium.commands.arguments import build_parser
from evalium.coverage import denominator_digest
from evalium.experiment.runner import prepare_experiment
from evalium.generation.prompts import prompt_manifest
from evalium.leakage.inventory import _writer_prompts
from evalium.results import compare_models, marginal_credit, summarize
from evalium.results.population import token_buckets, wilson


def fixture(root):
    ids = ["pkg__a-1", "pkg__a-2", "pkg__b-3"]
    arms = ["baseline", "guided"]
    write_json(root / "cohort.json", dict(instances=ids, arms=arms, model="m", dataset_revision="rev"))
    for name in ids[:2]:
        path = root / name
        path.mkdir()
        results = [dict(instance=name, arm=arm, status="evaluated", behavioral_candidate=True, p2p=True,
                        denominator_sha256="x", changed_lines=2, hit=1, raw_changed_coverage=.5) for arm in arms]
        if name == ids[1]:
            results[1].update(status="no_shared_draft")
        write_json(path / "result.json", dict(instance=name, image_id="img", dataset_revision="rev",
                                              status="ready", phase="complete", runs=results))
    return root / ids[0] / "result.json"


def test_full_denominator_survives_partial_outcomes_and_missing_repositories(tmp_path):
    fixture(tmp_path)
    report = summarize(tmp_path)
    result = report["delivery_by_pr"]["guided"]
    assert result["delivered"] == 1 and result["assigned"] == 3
    assert result["repository_macro_rate"] == .25
    assert result["repositories"]["pkg__b"]["rate_without_repository"] == .5
    paired, = report["comparisons"]
    assert paired["evaluated_pairs"] == 1
    assert paired["all_assigned_delivery"]["counts"] == {"left_only": 1, "both": 1, "neither": 1}
    assert paired["all_assigned_delivery"]["right_minus_left_delivery_rate"] == -1/3
    assert report["stage_token_accounting"]["guided"]["totals_on_measured"] is None
    assert wilson(10, 10) == pytest.approx([0.7224672, 1]) and wilson(0, 0) is None


@pytest.mark.parametrize("bad", [{"p2p": "false"}, {"behavioral_candidate": 1}, {"stable_flip": False},
                                 {"raw_flip": False}, {"status": "unobserved"}])
def test_truthy_and_contradictory_outcomes_never_deliver(tmp_path, bad):
    path = fixture(tmp_path)
    record = json.loads(path.read_bytes())
    record["runs"][1].update(bad)
    write_json(path, record)
    assert summarize(tmp_path)["arms"]["guided"]["candidate_and_p2p"] == 0


def test_equal_counts_on_different_lines_are_not_comparable(tmp_path):
    path = fixture(tmp_path)
    record = json.loads(path.read_bytes())
    panel = {"file.py": {"eligible": [1, 2]}}
    record["preflight"] = [{"revision": "head", "status": "passed", "changed_lines": panel}]
    for run, points in zip(record["runs"], ([1, 2], [1, 3]), strict=True):
        run.update(denominator_sha256=denominator_digest({"file.py": {"eligible": points}}), marginal_hit=1)
    write_json(path, record)
    assert marginal_credit(record, record["runs"][1], True) == (None, "candidate_panel_coordinates_differ")
    assert summarize(tmp_path)["comparisons"][0]["comparable_coverage_pairs"] == 0


def test_model_pairing_checks_preflight_identity_even_for_same_image_and_panel(tmp_path):
    path = fixture(tmp_path)
    record = json.loads(path.read_bytes())
    write_json(path, dict(record, preflight_sha256="a" * 64))
    first = summarize(tmp_path)
    write_json(path, dict(record, preflight_sha256="b" * 64))
    second = summarize(tmp_path)
    for result in compare_models({"a": first, "b": second}):
        assert result["counts"]["incomparable_environment"] == 1
        assert result["all_assigned_delivery"]["assigned"] == 3


def test_model_pairing_rejects_duplicate_rows_and_mismatched_environment(tmp_path):
    path = fixture(tmp_path)
    study = summarize(tmp_path)
    other = deepcopy(study)
    other["instances"][0]["patch_sha256"] = "changed"
    results = compare_models({"a": study, "b": other})
    assert results[0]["counts"]["incomparable_environment"] == 1
    other["instances"][1] = other["instances"][0]
    with pytest.raises(ValueError, match="one row"):
        compare_models({"a": study, "b": other})
    record = json.loads(path.read_bytes())
    record["runs"][1]["instance"] = "wrong"
    write_json(path, record)
    with pytest.raises(ValueError, match="different instance"):
        summarize(tmp_path)


def test_disjoint_tokens_require_complete_consistent_calls():
    call = dict(prompt_tokens=20, cache_read_tokens=9, cache_write_tokens=4, completion_tokens=8, reasoning_tokens=1)
    usage = dict(dispatch_count=1, usage_complete=True, calls=[call])
    buckets = token_buckets(usage)
    assert buckets == dict(dispatch_count=1, uncached_input_tokens=7, cache_read_tokens=9,
                           cache_write_tokens=4, completion_tokens=8)
    assert token_buckets({**usage, "usage_complete": False}) is None
    assert token_buckets({**usage, "reported_token_totals": {}}) is None
    usage.update(dispatch_count=2, calls=[call, dict(call, cache_read_tokens=17)])
    assert token_buckets(usage) is None


def test_judge_assets_are_not_writer_evidence():
    writer = prompt_manifest("testing", writer_interventions=["paired_focus"])
    full = prompt_manifest("testing", writer_interventions=["paired_focus"], semantic_judge=True)
    doc = dict(semantic_judges=[{"label": "judge"}], prompts=full)
    assert _writer_prompts(doc) == writer
    full["asset_sha256"]["testing.md"] = "drift"
    assert _writer_prompts(doc) != writer
    del full["asset_sha256"]["semantic_judge.md"]
    with pytest.raises(ValueError, match="missing semantic"):
        _writer_prompts(doc)


def test_selection_replay_binds_order_before_dispatch(tmp_path):
    manifest = tmp_path / "manifest.toml"
    manifest.write_text('version=1\ninstances=["a","b"]\nmodels=[{label="m",model="x",budget_usd=1}]')
    args = build_parser().parse_args(["experiment", str(manifest), "--selection", "selection.json",
                                      "--jobs", "3", "--image-pins", "pins.json"])
    assert args.jobs == 3 and args.image_pins.name == "pins.json"
    data = {"instances": ["a", "b"], "selection_sha256": "hash"}
    with patch("evalium.cohort_screen.prepare", return_value=data):
        _, _, spec, _ = prepare_experiment(manifest, tmp_path, jobs=args.jobs, selection=args.selection)
        assert spec["selection_sha256"] == "hash" and spec["jobs"] == 3
        data["instances"].reverse()
        with pytest.raises(ValueError, match="order"):
            prepare_experiment(manifest, tmp_path, selection=args.selection)


def test_verified_recovery_needs_explicit_evaluation_and_pr_identity(tmp_path):
    from evalium.cohort import recovery_record

    checkpoint = {"instance": tmp_path.name, "dataset_revision": "rev", "phase": "paired_generation"}
    write_json(tmp_path / "result.json", checkpoint)
    row = {"arm": "guided", "p2p": True, "behavioral_candidate": True}
    pair = {"instance": tmp_path.name, "runs": [row]}
    write_json(tmp_path / "pair.json", pair)
    assert not recovery_record(tmp_path, ["guided"])["solved_by_arm"]["guided"]
    row.update(instance="wrong", status="evaluated")
    write_json(tmp_path / "result.json", checkpoint)
    write_json(tmp_path / "pair.json", pair)
    with pytest.raises(ValueError, match="another PR"):
        recovery_record(tmp_path, ["guided"])
