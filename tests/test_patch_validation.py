"""A panel diagnostic must not credit missing or unresolved outcomes."""
import json

import pytest

from evalium.artifacts import write_json
from evalium.case import sha
from evalium.discrimination.scoring import panel_metrics
from evalium.experiment.patch_validation import _observation, _summarize, patch_validation
from evalium.sandbox import reference_verdict


def test_rates_are_macro_and_require_joint_success_on_the_same_pr():
    def observe(wrong, correct):
        variants = {str(i): {"role": "partial_fix", "status": "calibrated"} for i in range(len(wrong))}
        variants["control"] = {"role": "accepted_control", "status": "calibrated"}
        records = {key: {"outcome": value} for key, value in zip(variants, [*wrong, correct], strict=True)}
        return _observation(True, panel_metrics(variants, records, True), "complete")

    rates = _summarize({
        "a": observe(["rejected"] * 4, "rejected"),
        "b": observe(["accepted"], "accepted"),
        "c": observe(["rejected", "inconclusive"], "accepted"),
    })["bounds"]
    assert rates["wdr"] == [0.5, 2 / 3]
    assert rates["car"] == [2 / 3, 2 / 3]
    assert rates["ct_wdr"] == [1 / 3, 2 / 3]
    assert rates["ct_f1"][0] == pytest.approx(4 / 9)
    assert rates["jvr"] == [0, 1 / 3]


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "study"
    frozen = root / "frozen"
    frozen.mkdir(parents=True)
    write_json(root / "experiment.json", {"version": 1, "instances": ["a", "b"],
               "panel_hashes": {"a": "sealed"}, "models": [{"label": "model", "model": "m", "budget_usd": 1}]})
    before = {"revision": "base", "test": "test_x", "status": "assertion_failure",
              "in_test_body": True, "exception": "AssertionError", "detail": "wrong value"}
    after = {"revision": "head", "test": "test_x", "status": "passed"}
    score = reference_verdict([before, after] * 3, None)
    score["p2p"] = {"baseline": [{"revision": r, "status": "passed"} for r in ("base", "head")],
                    "with_candidate": {**after, "panel": {"status": "passed"}}, "passed": True}
    entry = {"instance": "a", "model": "m", "guided": True, "arm": "guided", "candidate": "c.py",
             "candidate_sha256": sha(b"c"), "report": "r.json"}
    (frozen / "c.py").write_bytes(b"c")
    write_json(frozen / "r.json", {"generation": entry, "candidate_sha256": sha(b"c"), "instance": "a",
                                   "score": score, "base_commit": "base", "patch_sha256": "fix", "image": "img"})
    entry["report_sha256"] = sha((frozen / "r.json").read_bytes())
    write_json(frozen / "freeze.json", [entry])
    directory = root / "panels/a"
    directory.mkdir(parents=True)
    variants = [{"role": role, "id": role, "sha256": sha(role.encode()), "status": "calibrated",
                 "preexisting_panel": {"status": "passed"}, "witness": [obs] * 3}
                for role, obs in (("partial_fix", before), ("accepted_control", after))]
    write_json(directory / "discrimination.json", {
        "instance": "a", "panel_sha256": "sealed", "production_patch_sha256": "fix", "base_commit": "base",
        "image_id": "img", "witness_reference": score, "status": "complete", "variants": variants,
        "candidates": [{**entry, "reference": score, "variants": {
            v["id"]: {"observations": v["witness"], "outcome": "wrong"} for v in variants}}],
    })
    return root


def test_regrade_raw_evidence_and_preserve_missing_arms(experiment):
    model = patch_validation(experiment)["models"]["model"]
    assert model["baseline"]["missing_candidates"] == 2
    assert model["guided"]["assigned"] == 2
    assert model["guided"]["bounds"]["jvr"] == [0.5, 0.5]
    assert model["guided"]["joint_statuses"] == {"validated": 1, "no_candidate": 1}
    (experiment / "panels/a/discrimination.json").unlink()
    missing = patch_validation(experiment)["models"]["model"]["guided"]
    assert missing["bounds"]["jvr"] == [0, 0.5]
    assert missing["joint_statuses"]["not_run"] == 1


@pytest.mark.parametrize("mutation", ["duplicate", "panel", "instance", "candidate", "assessment"])
def test_reject_ambiguous_or_unbound_evidence(experiment, mutation):
    path = experiment / "panels/a/discrimination.json"
    panel = json.loads(path.read_bytes())
    assessment = None
    if mutation == "duplicate":
        panel["variants"][1]["sha256"] = panel["variants"][0]["sha256"]
    elif mutation == "instance":
        panel["instance"] = "b"
    elif mutation == "panel":
        panel["panel_sha256"] = "other"
    elif mutation == "candidate":
        panel["candidates"][0]["candidate_sha256"] = "other"
    else:
        assessment = experiment.parent
        write_json(assessment / "assessment.json", {"freeze_sha256": "other"})
    write_json(path, panel)
    with pytest.raises(ValueError):
        patch_validation(experiment, assessment)
