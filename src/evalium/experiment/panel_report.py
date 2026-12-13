"""Join independent panel observations, paired arms and blinded ballots after freeze."""

import json
from collections import Counter

from ..artifacts import write_json
from ..benchmark import MATCHED_CALLS
from ..case import sha
from ..discrimination.automatic import comparison
from ..discrimination.calibration import audit_panel_votes
from ..discrimination.scoring import score_panel
from ..evaluation import checked_reference
from .panel_batch import _verify, load_assignment


def _read(path):
    return json.loads(path.read_bytes())


def _check_reference(record):
    scored = checked_reference(record["observations"], record["p2p"], None)
    if scored["behavioral_candidate"] is not record["behavioral_candidate"]:
        raise ValueError("Reference flag differs from repeated observations")
    return scored["behavioral_candidate"] and scored["p2p"]["passed"]


def _check_panel(report, entries, frozen):
    """Match the whole PR, not only the candidates that survived replay."""
    if not _check_reference(report["witness_reference"]):
        raise ValueError("Invalid reference witness")
    expected = {e["report_sha256"]: e for e in entries if e["instance"] == report["instance"]}
    matched = {}
    for row in report["candidates"]:
        entry = expected.pop(row["report_sha256"], None)
        if not entry or any(row[k] != entry[k] for k in entry):
            raise ValueError("Unexpected or duplicate panel candidate")
        source = _read(frozen / entry["report"])
        if (source["base_commit"] != report["base_commit"] or source["patch_sha256"] != report["production_patch_sha256"]
                or (source.get("image_id") or source["image"]) != report["image_id"]):
            raise ValueError("Panel revision or image differs from generation")
        eligible = _check_reference(row["reference"])
        delivered = _check_reference(source["score"])
        matched[row["model"], row["arm"]] = (row, source, delivered and eligible)
    if expected or not matched:
        raise ValueError("Incomplete panel candidate list")
    return matched


def _disagreements(variants, guided, hardening, labels_by_arm=("guided", "hardening")):
    """Only call a differential detection when both tests have conclusive outcomes."""
    labels = {"partial_fix": "rejected", "accepted_control": "accepted"}
    counts = {role: Counter() for role in labels}
    differences = []
    for variant in variants:
        key, role = variant["id"], variant["role"]
        outcomes = [r["variants"].get(key, {}).get("outcome") for r in (guided, hardening)]
        if variant["status"] != "calibrated" or any(v not in {"accepted", "rejected"} for v in outcomes):
            counts[role]["unmeasured"] += 1
        elif outcomes[0] == outcomes[1]:
            counts[role]["both" if outcomes[0] == labels[role] else "neither"] += 1
        else:
            winner = labels_by_arm[0] if outcomes[0] == labels[role] else labels_by_arm[1]
            counts[role][winner + "_only"] += 1
            differences.append({"variant": key, "role": role, "correct_arm": winner})
    return {"by_role": {k: dict(v) for k, v in counts.items()}, "differences": differences}


def _paired(root, pr, model, matched, ceiling, variants, *, ablation=False, writer_only=False):
    arms = ("hardening_control" if ablation else "guided", "judge")
    if writer_only:
        arms = ("guided", "hardening_control")
    rows = [matched.get((model.model, arm)) for arm in arms]
    if not all(rows):
        return {"status": "missing_arm"}
    first, second = rows
    if not all(r[2] and r[0]["reference_eligible"] is True for r in rows):
        return {"status": "ineligible_reference"}
    case = root / "models" / model.label / pr
    protocols = [r[1]["generation"]["protocol"] for r in rows]
    keys = ("draft_sha256", "draft_conversation", "common_coverage_targets", "prompts")
    if any(protocols[0][key] != protocols[1][key] for key in keys) or not second[1].get("hardening"):
        raise ValueError("Inconsistent draft, targets, prompts or missing hardening ledger")
    calls = {}
    for arm, protocol in zip(arms, protocols, strict=True):
        stage = case / arm
        usage = _read(stage / "usage.json")
        reviewer = stage / "reviewer/usage.json"
        debit = _read(reviewer)["dispatch_count"] if reviewer.exists() else 0
        adaptive = arm != "guided" and "adaptive_hardening" in protocol.get("writer_interventions", [])
        if adaptive:
            from ..leakage.adaptive import verify_adaptive
            verify_adaptive(stage, protocol, usage, matched[model.model, arm][1]["hardening"])
        if arm == "judge" and (not adaptive or protocol["adaptive_decision"] == "review_gap"):
            review = _read(stage / "behavior-review.json")
            if review["dispatches"] != 1 or (not debit and review["model"] != model.model):
                raise ValueError("Missing or mismatched hardening review")
        if (usage.get("usage_complete") is not True or len(usage["calls"]) != usage["dispatch_count"]
                or (debit and arm != "judge") or (not adaptive and usage["dispatch_count"] < 1)):
            raise ValueError("Missing or mismatched dispatch evidence")
        calls[arm] = usage["dispatch_count"] + debit
        if (protocol["arm"] != arm or _read(stage / "protocol.json") != protocol
                or usage["model"] != model.model or usage["dispatch_limit"] + debit != ceiling
                or not 0 <= debit <= 1 or not 0 <= usage["dispatch_count"] <= usage["dispatch_limit"]):
            raise ValueError("Inconsistent arm identity or dispatch budget")
    if ablation:
        ledgers = [r[1]["hardening"] for r in rows]
        if (ledgers[0]["offered_edits"] != ledgers[1]["offered_edits"]
                or ledgers[0]["attempts"][0]["outcomes"] != ledgers[1]["attempts"][0]["outcomes"]
                or protocols[0]["measured_opportunity"] != protocols[1]["measured_opportunity"]):
            return {"status": "different_training_evidence"}
    labels = ("without_review", "with_review") if ablation else ("guided", "hardening")
    effects = _disagreements(variants, first[0], second[0], labels)
    left, right = [row[0]["validation_profile"] for row in rows]
    a, b = [v["balanced_accuracy_bounds"] for v in (left, right)]
    # Conservative interval over ALL proposals, including calibration failures.
    delta = [b[0] - a[1], b[1] - a[0]] if a and b else None
    usable = all(any(k != "unmeasured" for k in group) for group in effects["by_role"].values())
    return {"status": "paired" if usable else "inconclusive", "dispatches": calls, "ceiling": ceiling,
            "observed": effects,
            labels[0]: left, labels[1]: right, f"{labels[1]}_minus_{labels[0]}_ba_bounds": delta,
            **({"opportunity": protocols[1]["measured_opportunity"]} if ablation else {})}


def build_report(root, output):
    plan, entries, _ = load_assignment(root)
    identity = _read(output / "assessment.json")
    if (identity["freeze_sha256"] != sha((root / "frozen/freeze.json").read_bytes())
            or identity["experiment_sha256"] != sha((root / "experiment.json").read_bytes())):
        raise ValueError("Assessment does not match the sealed experiment")
    assigned = {e["instance"] for e in entries}
    ballots = {j.label: root / "review/judges" / j.label / "judge-ballot.json" for j in plan.semantic_judges}
    records = {}
    for pr in plan.instances:
        target = output / "panels" / pr
        digest = identity["witnesses"][pr]
        second = identity.get("confirmations", {}).get(pr)
        if pr in assigned and digest and "confirmations" in identity and not second:
            records[pr] = {"status": "no_confirmation"}
            continue
        if pr not in assigned or digest is None or not target.exists():
            status = "no_candidate" if pr not in assigned else ("no_witness" if not digest else "not_run")
            records[pr] = {"status": status}
            continue
        status = _verify(target, digest, pr, second)
        details = records[pr] = {"status": status}
        if status in {"insufficient_proposals", "reference_control_failed"}:
            continue
        path = target / "automatic.json"
        panel = score_panel(_read(path))
        if second and not _check_reference(panel["confirmation_reference"]):
            raise ValueError("Invalid confirmation reference")
        matched = _check_panel(panel, entries, root / "frozen")
        if second:
            details["disputes"] = [
                {"id": v["id"], "role": v["role"], "primary": v["witness_outcome"],
                 "confirmation": v["confirmation_outcome"],
                 "diagnostic_only": [{"arm": c["arm"], "model": c["model"],
                                      "outcome": c["variants"].get(v["id"], {}).get("disputed_replay")}
                                     for c in panel["candidates"]]}
                for v in panel["variants"] if v["status"] == "disputed"
            ]
        calibrated = Counter(v["role"] for v in panel["variants"] if v["status"] == "calibrated")
        details.update(status=panel["status"], planned=len(panel["variants"]), calibrated=dict(calibrated))
        manual = root / "panels" / pr / "discrimination.json"
        if manual.exists():
            sealed = score_panel(_read(manual))
            if sealed["panel_sha256"] != _read(root / "experiment.json").get("panel_hashes", {}).get(pr):
                raise ValueError("Manual panel differs from preregistration")
            if sealed["status"] != "reference_control_failed":
                _check_panel(sealed, entries, root / "frozen")
                details["manual_comparison"] = comparison(sealed, panel)
        if set(calibrated) != {"partial_fix", "accepted_control"}:
            continue
        details["ratings"] = {}
        for judge in plan.semantic_judges:
            ballot = ballots[judge.label]
            if ballot.is_file():
                audit = audit_panel_votes(root, ballot, path)
                if audit["reviewer"] != judge.reviewer.strip():
                    raise ValueError("Ballot reviewer differs from assigned judge")
                own = {e["candidate_sha256"] for e in entries if e["instance"] == pr and e["model"] == judge.model}
                for profile in audit["profiles"]:
                    profile["includes_own_model"] = profile["candidate_sha256"] in own
                details["ratings"][judge.label] = audit
        if plan.refinement_protocol == "hardening":
            details["pairs"] = {m.label: _paired(root, pr, m, matched, plan.calls_per_stage or MATCHED_CALLS, panel["variants"],
                                                writer_only="writer_hardening" in plan.writer_interventions)
                                for m in plan.models}
            if "paired_hardening" in plan.writer_interventions:
                details["review_ablation"] = {
                    m.label: _paired(root, pr, m, matched, plan.calls_per_stage or MATCHED_CALLS,
                                     panel["variants"], ablation=True) for m in plan.models
                }
    ratings = {}
    for judge in plan.semantic_judges:
        profiles = [p for item in records.values()
                    for p in item.get("ratings", {}).get(judge.label, {}).get("profiles", [])]
        other = [p for p in profiles if not p["includes_own_model"] and p["measured_outcomes"]]
        ratings[judge.label] = {
            "distinct_pr_candidates": len(profiles),
            "including_own_model": sum(p["includes_own_model"] for p in profiles),
            "measured_other_model_decisions": dict(Counter(p["decision"] for p in other)),
            "measured_other_model_flags": dict(Counter(flag for p in other for flag in p["review_flags"])),
        }
    return {"assigned": len(plan.instances), "assessment_sha256": sha((output / "assessment.json").read_bytes()),
            "review_diagnostics": ratings,
            "ballot_sha256": {label: sha(path.read_bytes()) for label, path in ballots.items() if path.is_file()},
            "instances": records,
            "status_counts": dict(Counter(row["status"] for row in records.values())),
            "assigned_model_pr_pairs": len(plan.instances) * len(plan.models),
            "measurable_hardening_pairs": sum(p["status"] == "paired" for row in records.values()
                                               for p in row.get("pairs", {}).values()),
            "both_roles_calibrated": sum("ratings" in row for row in records.values()),
            "missing_ballots": [label for label, path in ballots.items() if not path.is_file()],
            "shared_judge_writer_models": sorted({j.model for j in plan.semantic_judges}
                                                  & {m.model for m in plan.models})}


def publish_report(root, output):
    report = build_report(root, output)
    plan, _, _ = load_assignment(root)
    if any(j.forecast for j in plan.semantic_judges) and not report["missing_ballots"]:
        from .judge_calibration import calibrate_judges

        dirs = [root / "review/judges" / j.label for j in plan.semantic_judges if j.forecast]
        forecasts = calibrate_judges(root, output, dirs, panel_report=report)
        for judge, audit in zip((j for j in plan.semantic_judges if j.forecast), forecasts["reviews"], strict=True):
            if audit["model"] != judge.model or audit["protocol"] != "blind-forecast-v2":
                raise ValueError("Forecast reviewer differs from study assignment")
            report["review_diagnostics"][judge.label]["calibration"] = audit["summary"]
    write_json(output / "panel-summary.json", report)
    return {k: v for k, v in report.items() if k != "instances"}
