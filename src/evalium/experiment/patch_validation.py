"""Offline SWEPatchTest-inspired diagnostics for Evalium's independent panels.

Each assigned PR contributes once per model and arm. Unlike SWEPatchTest,
the reference gate is repeated behavioral F2P plus P2P and the controls
are witness-calibrated variants. These numbers are not benchmark scores.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from ..artifacts import sha
from ..discrimination.scoring import score_panel
from .panel_batch import _verify, load_assignment
from .panel_report import _check_panel, _check_reference, _read


def _panel(root, assignment, pr, assessment):
    if assessment is None:
        digest = assignment.get("panel_hashes", {}).get(pr)
        path = root / "panels" / pr / "discrimination.json"
        if not digest or not path.is_file():
            return None, "not_run" if digest else "not_assigned_panel"
    else:
        target = assessment / "panels" / pr
        witness = assignment["witnesses"][pr]
        confirmation = assignment.get("confirmations", {}).get(pr)
        if not witness:
            return None, "no_witness"
        if "confirmations" in assignment and not confirmation:
            return None, "no_confirmation"
        if not target.exists():
            return None, "not_run"
        status = _verify(target, witness, pr, confirmation)
        if status in {"insufficient_proposals", "reference_control_failed"}:
            return None, status
        path = target / "automatic.json"
        digest = sha((target / "automatic/panel.json").read_bytes())
    panel = _read(path)
    if panel["instance"] != pr or panel["panel_sha256"] != digest:
        raise ValueError(f"{pr}: unexpected panel identity")
    if panel["status"] == "reference_control_failed":
        return None, panel["status"]
    if "confirmation_reference" in panel and not _check_reference(panel["confirmation_reference"]):
        raise ValueError(f"{pr}: invalid confirmation reference")
    if len({v["sha256"] for v in panel["variants"]}) != len(panel["variants"]):
        raise ValueError(f"{pr}: duplicate patch in independent panel")
    panel = score_panel(panel)
    if not panel.get("calibration_yield", {}).get("quota_met", True):
        return None, "calibration_quota_unmet"
    return panel, panel["status"]


def _observation(reference, candidate, status):
    row = {"reference_qualified": reference, "panel_status": status}
    if candidate is None:
        upper = int(reference is not None)
        return {**row, "joint_status": status, "wdr": [0, upper], "car": [0, upper]}
    profile = candidate["validation_profile"]
    return {**row, "joint_status": profile["joint_validation_status"] if reference else "ineligible_reference",
            "wdr": profile["wrong_detection_bounds"], "car": profile["correct_acceptance_bounds"],
            "counts": candidate["identification_bounds"]}


def _summarize(rows):
    """First bound each task, then macro-average. Never multiply aggregate rates."""
    values = list(rows.values())
    if not values:
        raise ValueError("No assigned PRs")
    result = {"assigned": len(rows), "joint_statuses": dict(Counter(v["joint_status"] for v in values)),
              "reference_qualified": sum(v["reference_qualified"] is True for v in values),
              "missing_candidates": sum(v["reference_qualified"] is None for v in values)}
    bounds = {}
    for metric in ("wdr", "car"):
        bounds[metric] = [fmean(row[metric][i] for row in values) for i in (0, 1)]
        bounds["ct_" + metric] = [fmean(row[metric][i] == 1 for row in values) for i in (0, 1)]
    for prefix in ("", "ct_"):
        rates = zip(bounds[prefix + "wdr"], bounds[prefix + "car"], strict=True)
        bounds[prefix + "f1"] = [2 * w * c / (w + c) if w + c else 0 for w, c in rates]
    bounds["jvr"] = [fmean(row["reference_qualified"] is True and row["wdr"][i] == row["car"][i] == 1
                            for row in values) for i in (0, 1)]
    return {**result, "bounds": bounds, "instances": rows}


def patch_validation(root, assessment=None):
    """Regrade raw panel observations separately for manual or automatic panels."""
    plan, entries, arms = load_assignment(root)
    manifest = sha((root / "experiment.json").read_bytes())
    freeze = sha((root / "frozen/freeze.json").read_bytes())
    if assessment is None:
        assignment = _read(root / "experiment.json")
    else:
        assignment = _read(assessment / "assessment.json")
        if assignment["freeze_sha256"] != freeze or assignment["experiment_sha256"] != manifest:
            raise ValueError("Assessment differs from frozen assignment")
    groups = {(m.model, arm): {} for m in plan.models for arm in arms}
    for pr in plan.instances:
        assigned = {(e["model"], e["arm"]): e for e in entries if e["instance"] == pr}
        panel, status = _panel(root, assignment, pr, assessment)
        matched = _check_panel(panel, entries, root / "frozen") if panel else {}
        for key, rows in groups.items():
            if key not in assigned:
                rows[pr] = _observation(None, None, "no_candidate")
            elif panel:
                candidate, _, eligible = matched[key]
                rows[pr] = _observation(eligible, candidate, status)
            else:
                source = _read(root / "frozen" / assigned[key]["report"])
                rows[pr] = _observation(_check_reference(source["score"]), None, status)
    return {
        "scope": "Evalium behavioral F2P + P2P and independent panels. Not official SWEPatchTest scores.",
        "bounds_policy": "Equal PR weights. Lower gives unresolved outcomes no credit. Upper allows unresolved "
                         "panel outcomes, but no missing or ineligible candidate can jointly validate.",
        "panels": "automatic" if assessment else "manual",
        "experiment_sha256": manifest, "freeze_sha256": freeze,
        "models": {m.label: {arm: _summarize(groups[m.model, arm]) for arm in arms} for m in plan.models},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--assessment", type=Path, help="Use independent panel-batch output instead of manual panels")
    args = parser.parse_args()
    print(json.dumps(patch_validation(args.experiment, args.assessment), indent=2))


if __name__ == "__main__":
    main()
