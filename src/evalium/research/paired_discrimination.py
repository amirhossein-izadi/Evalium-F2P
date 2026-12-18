"""Paired, control-gated fault detection on an assigned cohort of frozen PRs."""

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ..artifacts import sha
from ..scoring.outcomes import variant_outcome, witness_outcome
from ..discrimination.scoring import candidate_reference
from .freeze import read_frozen

ARMS = ("guided", "judge")
PANEL_REPETITIONS = 3


def _by_id(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key} in paired evidence")
    return result


def compare_panel(panel, report, model, arm_pair=ARMS):
    """Preserve every assigned partial fix, including unmeasured variants."""
    rows = [] if report is None else report["candidates"]
    observed = _by_id([] if report is None else report["variants"], "id")
    candidates = _by_id([r for r in rows if r["model"] == model and r["arm"] in arm_pair], "arm")
    variants = _by_id(panel["variants"], "id")
    if set(observed) - variants.keys():
        raise ValueError("Unknown variant in measured panel")
    for name, variant in observed.items():
        if any(variant[k] != variants[name][k] for k in ("role", "sha256")):
            raise ValueError(f"Measured variant differs from assigned variant: {name}")
    if report is not None:
        if (report["instance"], report["base_commit"], report["production_patch_sha256"]) != (
                panel["instance"], panel["base_commit"], panel["patch_sha256"]):
            raise ValueError("Panel and measured result disagree on production revision")
        if any(row["instance"] != panel["instance"] for row in candidates.values()):
            raise ValueError("Candidate belongs to a different instance")
    controls = [v for v in variants if variants[v]["role"] == "accepted_control"]
    faults = [v for v in variants if variants[v]["role"] == "partial_fix"]
    if not controls or not faults or len(controls) + len(faults) != len(variants):
        raise ValueError("Both partial fixes and equivalent controls are required")

    def verdict(candidate, test, variant):
        calibration = observed.get(variant, {})
        witness_reference = report.get("witness_reference", {})
        witness = calibration.get("witness", [])
        reference_replays = witness_reference.get("observations", [])
        witness_test = reference_replays[0].get("test") if reference_replays else None
        expected = "accepted" if variants[variant]["role"] == "accepted_control" else "rejected"
        if (calibration.get("status") != "calibrated" or not witness_reference.get("behavioral_candidate")
                or not witness_reference.get("p2p", {}).get("passed")
                or calibration.get("preexisting_panel", {}).get("status") != "passed"
                or len(witness) != PANEL_REPETITIONS
                or witness_outcome(witness, witness_test, witness_reference) != expected):
            return "inconclusive"
        if ("confirmation_sha256" in report or "confirmation_reference" in report
                or "confirmation" in calibration or str(report.get("scoring_protocol")).startswith("shared-origin-two-witness-")):
            confirmation = report.get("confirmation_reference") or {}
            selector, eligible = candidate_reference(confirmation)
            extra = calibration.get("confirmation", [])
            if (not report.get("confirmation_sha256") or not eligible or len(extra) != PANEL_REPETITIONS
                    or witness_outcome(extra, selector, confirmation) != expected):
                return "inconclusive"
        observations = candidate["variants"].get(variant, {}).get("observations", [])
        if len(observations) != PANEL_REPETITIONS:
            return "inconclusive"
        return variant_outcome(observations, test, witness)

    arms = {}
    for arm in arm_pair:
        row = candidates.get(arm)
        test, trusted = candidate_reference((row or {}).get("reference") or {})
        control_values = {v: verdict(row, test, v) if trusted else "inconclusive" for v in controls}
        if row is None:
            status = "missing_candidate"
        elif trusted is False:
            status = "failed_reference"
        elif trusted is None:
            status = "unknown_reference"
        elif "rejected" in control_values.values():
            status = "rejected_control"
        elif "inconclusive" in control_values.values():
            status = "unmeasured_control"
        else:
            status = "eligible"
        outcomes = {v: verdict(row, test, v) if status == "eligible" else "inconclusive" for v in faults}
        arms[arm] = {"status": status, "controls": control_values, "partial_fixes": outcomes}

    counts = Counter()
    lo = hi = 0
    for name in faults:
        pair = tuple(arms[a]["partial_fixes"][name] for a in arm_pair)
        if "inconclusive" in pair:
            counts["unknown"] += 1
        else:
            counts[{("rejected", "rejected"): "both", ("accepted", "accepted"): "neither",
                    ("accepted", "rejected"): f"{arm_pair[1]}_only", ("rejected", "accepted"): f"{arm_pair[0]}_only"}[pair]] += 1
        left, right = pair
        lo += int(right == "rejected") - int(left != "accepted")
        hi += int(right != "accepted") - int(left == "rejected")
    total = len(faults)
    direction = "uncertain"
    if lo > 0:
        direction = arm_pair[1]
    elif hi < 0:
        direction = arm_pair[0]
    elif lo == hi == 0:
        direction = "tie"
    return {"instance": panel["instance"], "arms": arms, "assigned_partial_fixes": total,
            "variant_pairs": {k: counts[k] for k in ("both", "neither", f"{arm_pair[1]}_only", f"{arm_pair[0]}_only", "unknown")},
            "delta_kill_count_bounds": [lo, hi], "delta_fraction_bounds": [lo / total, hi / total],
            "direction": direction}


def summarize(pairs, arm_pair=ARMS):
    if not pairs or len({p["instance"] for p in pairs}) != len(pairs):
        raise ValueError("Expected a nonempty set of distinct assigned PRs")
    bounds = [sum(Fraction(p["delta_kill_count_bounds"][side], p["assigned_partial_fixes"]) for p in pairs) / len(pairs)
              for side in (0, 1)]
    return {"assigned_prs": len(pairs), "directions": {k: sum(p["direction"] == k for p in pairs)
            for k in (*reversed(arm_pair), "tie", "uncertain")},
            "macro_delta_fraction_bounds": list(map(float, bounds)), "instances": pairs}


def compare_experiment(root: Path, plan_path: Path, model_label: str, arm_pair=ARMS):
    from ..experiment import load_experiment

    if len(arm_pair) != 2 or len(set(arm_pair)) != 2:
        raise ValueError("Choose two distinct arms")
    plan, panels, manifest = load_experiment(plan_path)
    recorded = json.loads((root / "experiment.json").read_text())
    if recorded != manifest or set(panels) != set(plan.instances):
        raise ValueError("The original experiment manifest and a panel for each assigned PR are required")
    model, = [m.model for m in plan.models if m.label == model_label]
    store = root / "models" / model_label
    cohort = json.loads((store / "cohort.json").read_text())
    protocol = cohort.get("review_protocol", {})
    if (cohort["model"] != model or cohort["instances"] != plan.instances or not set(arm_pair) <= set(cohort["arms"])
            or not protocol.get("reviewer_shares_writer_budget") or not protocol.get("stage_call_limit")
            or not protocol.get("draft_call_limit")):
        raise ValueError("Missing matched review budget or assigned cohort differs")
    frozen = root / "frozen"
    frozen_rows = {(r["instance"], r["model"], r["arm"]): r for r in read_frozen(frozen)} if frozen.exists() else {}
    summary_path = store / "summary.json"
    usage = _by_id(json.loads(summary_path.read_text())["instances"], "instance") if summary_path.exists() else {}
    pairs = []
    for instance in plan.instances:
        path, expected = panels[instance]
        panel_bytes = path.read_bytes()
        path = root / "panels" / instance / "discrimination.json"
        report = json.loads(path.read_text()) if path.exists() else None
        if report is not None:
            if report["panel_sha256"] != expected or sha(panel_bytes) != expected:
                raise ValueError("Wrong panel hash in paired evidence")
            drafts = set()
            for row in report["candidates"]:
                if row["model"] != model or row["arm"] not in arm_pair:
                    continue
                entry = frozen_rows.get((instance, model, row["arm"]))
                if not entry or any(row[k] != entry[k] for k in ("candidate_sha256", "report_sha256")):
                    raise ValueError("Panel candidate differs from freeze")
                source = json.loads((frozen / entry["report"]).read_text())
                if report["image_id"] != (source.get("image_id") or source["image"]):
                    raise ValueError("Panel image differs from generation")
                drafts.add(source["generation"]["protocol"]["draft_sha256"])
            if len(drafts) > 1:
                raise ValueError("Arms used different drafts")
        pair = compare_panel(json.loads(panel_bytes), report, model, arm_pair)
        instance_usage = usage.get(instance, {})
        pair["execution"] = {
            "infrastructure_status": instance_usage.get("infrastructure_status", "unobserved"),
            "phase": instance_usage.get("phase"), "error_type": instance_usage.get("error_type"),
            "arms": {a: instance_usage.get("arms", {}).get(a, {}).get("status", "unobserved") for a in arm_pair},
        }
        stage_usage = instance_usage.get("stage_usage", {})
        pair["usage"] = {k: stage_usage.get(k) for k in ("draft", *arm_pair)}
        verified_stages = 0
        for stage, telemetry in pair["usage"].items():
            if telemetry is None:
                continue
            calls = telemetry.get("dispatch_count")
            limit = protocol["draft_call_limit" if stage == "draft" else "stage_call_limit"]
            if calls is not None and (type(calls) is not int or not 0 <= calls <= limit):
                raise ValueError(f"Invalid dispatch count for {instance}/{stage}")
            if calls is not None and telemetry.get("usage_complete") is True:
                verified_stages += 1
        pair["complete_stage_usage"] = verified_stages == len(pair["usage"])
        pair["changed_line_fraction"] = {a: instance_usage.get("arms", {}).get(a, {}).get("covered_fraction") for a in arm_pair}
        pairs.append(pair)
    audit = root / "leakage-audit.json"
    audit_status = json.loads(audit.read_text())["status"] if audit.exists() else "unavailable"
    return {"model": model, "review_protocol": protocol, "model_settings": cohort.get("model_settings"),
            "leakage_audit": audit_status,
            "all_pairs_fully_observed": all(p["variant_pairs"]["unknown"] == 0 for p in pairs),
            "all_stage_usage_complete": all(p["complete_stage_usage"] for p in pairs),
            **summarize(pairs, arm_pair)}
