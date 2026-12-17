"""Run paired generation serially, preserving the denominator and failures."""
import json
import math
from pathlib import Path
import subprocess
import sys

from .observability import span
from .case import Instance, prepare, sha
from .coverage import denominator_digest
from .evaluation import reproduction_evidence
from .sandbox import Sandbox
from .artifacts import write_json
from .generation.diagnostics import interrupted_fork
from .generation.interventions import HARDENING_ARMS

ARMS = ("baseline", "guided")
MATCHED_CALLS = 6


def generation_arms(*, contrast=False, judge=False, refinement_protocol="legacy", writer_interventions=()):
    if "explore_draft" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("explore_draft requires iterative_repair")
    if "native_single_call" in writer_interventions and "single_submission" not in writer_interventions:
        raise ValueError("native_single_call requires single_submission")
    if "single_submission" in writer_interventions and "recover_submissions" not in writer_interventions:
        raise ValueError("single_submission requires recover_submissions")
    if "retain_trigger" in writer_interventions and "progress_repair" not in writer_interventions:
        raise ValueError("retain_trigger requires progress_repair")
    if "restore_teardown" in writer_interventions and "progress_repair" not in writer_interventions:
        raise ValueError("restore_teardown requires progress_repair")
    if "progress_repair" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("progress_repair requires iterative_repair")
    if "branch_repair" in writer_interventions and "adaptive_joint_repair" not in writer_interventions:
        raise ValueError("branch_repair requires adaptive_joint_repair")
    if "adaptive_joint_repair" in writer_interventions and "joint_repair" not in writer_interventions:
        raise ValueError("adaptive_joint_repair requires joint_repair")
    if "joint_repair" in writer_interventions and "observable_repair" not in writer_interventions:
        raise ValueError("joint_repair requires observable_repair")
    if "observable_repair" in writer_interventions and "progress_repair" not in writer_interventions:
        raise ValueError("observable_repair requires progress_repair")
    if "setup_probe" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("setup_probe requires iterative_repair")
    if "prerequisite_checks" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("prerequisite_checks requires iterative_repair")
    if "iterative_repair" in writer_interventions and "failure_repair" not in writer_interventions:
        raise ValueError("iterative_repair requires failure_repair")
    if "failure_repair" in writer_interventions and "draft_quality" not in writer_interventions:
        raise ValueError("failure_repair requires draft_quality")
    if "api_contracts" in writer_interventions and "draft_quality" not in writer_interventions:
        raise ValueError("api_contracts requires draft_quality")
    if "draft_quality" in writer_interventions and refinement_protocol in {"legacy", "repair_probe"}:
        raise ValueError("draft_quality requires a matched draft budget without another shared repair")
    from .generation.interventions import validate_hardening

    validate_hardening(writer_interventions)
    standalone = "writer_hardening" in writer_interventions
    if standalone and judge:
        raise ValueError("writer_hardening requires judge = false")
    if "contract_hardening" in writer_interventions and "adaptive_hardening" not in writer_interventions:
        raise ValueError("contract_hardening requires adaptive_hardening")
    if "adaptive_hardening" in writer_interventions and "hardening_v2" not in writer_interventions:
        raise ValueError("adaptive_hardening requires hardening_v2")
    if "hardening_v2" in writer_interventions and (not (judge or standalone) or refinement_protocol != "hardening"):
        raise ValueError("hardening_v2 requires a hardening judge")
    if "isolated_assertions" in writer_interventions and (not (judge or standalone) or refinement_protocol != "hardening"):
        raise ValueError("isolated_assertions requires a hardening judge")
    if "skip_saturated" in writer_interventions and (
        len(writer_interventions) != 1 or judge or contrast or refinement_protocol != "legacy"
    ):
        raise ValueError("skip_saturated requires standalone strict baseline/guided selection")
    if "behavioral_selection" in writer_interventions and (
        judge or contrast or refinement_protocol != "legacy"
    ):
        raise ValueError("behavioral_selection requires legacy baseline/guided with contrast off")
    if "paired_focus" in writer_interventions and (
        {"focused_refinement", "coverage_context"} & set(writer_interventions)
        or judge or contrast or refinement_protocol not in {"legacy", "matched"}
    ):
        raise ValueError("paired_focus requires a full-history guided control and contrast off")
    arms = list(ARMS)
    if refinement_protocol == "historical":
        arms.extend(("repair", "review"))
    if contrast:
        arms.append("contrast")
    if standalone:
        arms.append("hardening_control")
    if judge:
        arms.append("judge")
        if "paired_hardening" in writer_interventions:
            arms.append("hardening_control")
    if "coverage_context" in writer_interventions:
        arms.append("guided_context")
    if "paired_focus" in writer_interventions:
        arms.append("guided_focused")
    if {"scenario_extension", "preserve_on_gain", "paired_refinement"}.intersection(writer_interventions):
        from .generation.refinement_trial import EXTRA_ARMS, validate_trial

        if "paired_refinement" in writer_interventions:
            arms.extend(EXTRA_ARMS)
        validate_trial(writer_interventions, refinement_protocol, arms)
    return arms


def run_paired(sandbox, provider, output, provenance, *, contrast=False, contrast_mode="condition", judge=False,
               base_examples=True, prompt_profile="testing", evidence_router=None, refinement_protocol="legacy",
               preflight_head=None, calls_per_stage=MATCHED_CALLS, draft_access_context=False, feedback_policy=None,
               writer_interventions=(), reverse_guided=False):
    from .agent import generate_pair

    arms = generation_arms(contrast=contrast, judge=judge, refinement_protocol=refinement_protocol,
                           writer_interventions=writer_interventions)
    matched = judge or refinement_protocol != "legacy"
    study = {"dispatch_limit": calls_per_stage, "draft_dispatch_limit": calls_per_stage, "direct_draft": True} if matched else {}
    if refinement_protocol != "legacy":
        study["refinement_protocol"] = refinement_protocol
    if feedback_policy:
        study["feedback_policy"] = feedback_policy
    if writer_interventions:
        study["writer_interventions"] = writer_interventions
    order = arms.copy()
    trial = "paired_refinement" in writer_interventions
    if trial and reverse_guided:
        order.reverse()
    paired_arm = next((name for name in ("guided_context", "guided_focused") if name in arms), None)
    if reverse_guided and paired_arm:
        standard, treatment = order.index("guided"), order.index(paired_arm)
        order[standard], order[treatment] = order[treatment], order[standard]
    if "hardening_control" in arms and reverse_guided:
        a, b = order.index("judge" if judge else "guided"), order.index("hardening_control")
        order[a], order[b] = order[b], order[a]
    histories = generate_pair(sandbox, provider, output, order, contrast_mode, preflight_head=preflight_head,
                              base_examples=base_examples, prompt_profile=prompt_profile, evidence_router=evidence_router,
                              draft_access_context=draft_access_context, **study)
    return score_forks(sandbox, provider.model if histories else None, output, provenance, arms, histories, matched=matched,
                       base_examples=base_examples, evidence_router=evidence_router,
                       contrast=contrast, refinement_protocol=refinement_protocol,
                       writer_interventions=writer_interventions, refinement_order=order if trial or paired_arm or "hardening_control" in arms else None)


def score_forks(sandbox, model, output, provenance, arms, histories, *, matched, contrast,
                refinement_protocol, writer_interventions=(), refinement_order=None,
                base_examples=True, evidence_router=None):
    """Grade completed forks without relying on the baseline having finished."""
    from .generation.final_selection import qualified, relaunch_incumbent, score_screened
    from .generation.selection import select_candidate, target_recovery

    rows = []
    draft = next((history[0] for history in histories.values() if history), None)
    for arm in arms:
        run = output / arm
        if arm not in histories:
            rows.append({"arm": arm, "status": "no_shared_draft"})
            continue
        if histories[arm] is None:
            rows.append({"arm": arm, "status": interrupted_fork(run)})
            continue
        if not histories[arm] or histories[arm][0]["sha256"] != draft["sha256"]:
            raise ValueError("Missing or inconsistent shared draft across forks")
        hardening = None
        selection = None
        fallback_pool = histories[arm]
        if "behavioral_selection" in writer_interventions:
            from .generation.behavioral_selection import select_with_evidence

            with span("candidate.behavioral_selection", arm=arm):
                fallback_pool, reason, selection = select_with_evidence(sandbox, run, histories[arm])
            selected = fallback_pool[-1]
        elif arm in HARDENING_ARMS and refinement_protocol == "hardening":
            hardening = json.loads((run / "hardening.json").read_bytes())
            selected, = [row for row in histories[arm]
                         if (row["artifact"], row["sha256"]) == (hardening["selected"], hardening["selected_sha256"])]
            reason = "hardening_incumbent"
        else:
            selected, reason = select_candidate(histories[arm], prefer_revision_on_tie=contrast or matched)
        protocol = json.loads((run / "protocol.json").read_text())
        selection_replays = None
        with span("candidate.score", arm=arm) as fields:
            candidate, score = score_screened(sandbox, run, selected)
            fallback = selection is not None or "qualified_fallback" in writer_interventions
            if fallback and hardening is None and not qualified(score):
                restored, selection_replays = relaunch_incumbent(
                    sandbox, run, fallback_pool, selected, score,
                    prefer_revision_on_tie=selection is not None or contrast or matched
                )
                if restored is not None:
                    selected, candidate, score = restored
                    reason = "qualified_incumbent_after_final_replay"
            fields.update(behavioral_candidate=score["behavioral_candidate"], p2p=score["p2p"]["passed"],
                          verdict=score.get("verdict"))
        (run / "selected.py").write_bytes(candidate)
        recovery = target_recovery(draft, score, protocol)
        report = {
            **provenance, "draft_target_recovery": recovery,
            "candidate_sha256": selected["sha256"],
            "generation": {"model": model, "guided": arm != "baseline", "arm": arm,
                           "base_examples": base_examples, "evidence_router": evidence_router,
                           "prefer_revision_on_equal_coverage": contrast or matched,
                           "selected": selected["artifact"], "selection_reason": reason,
                           "behavior": selected["behavior"], "protocol": protocol},
            "score": score,
        }
        if arm == "judge" and refinement_protocol in {"probe", "repair_probe"}:
            from .generation.review_probes import conversion
            report["review_conversion"] = conversion(sandbox, run, histories[arm], selected)
        if selection is not None:
            report["behavioral_selection"] = selection
        if selection_replays is not None:
            report["selection_replays"] = selection_replays
        if hardening is not None:
            report["hardening"] = hardening
        (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        row = report_row(run, provenance["instance"], arm)
        row["coverage_feedback_shown"] = bool(protocol["uncovered_changed_lines_shown"] or protocol.get("uncovered_changed_branches_shown"))
        followup = protocol.get("continuation", {})
        if followup.get("lines") or followup.get("branches"):
            row["coverage_feedback_shown"] = True
        rows.append(row)
    draft_usage = json.loads((output / "draft" / "usage.json").read_text())
    summary = {"instance": provenance["instance"], "draft": {
        "estimated_cost_usd": draft_usage["estimated_cost_usd_without_cache_discount"],
        "calls": len(draft_usage["calls"]),
    }, "runs": rows}
    if refinement_order:
        summary["refinement_order"] = refinement_order
    if refinement_protocol == "repair_probe":
        summary["shared_repair"] = json.loads((output / "draft" / "shared-repair.json").read_bytes())
    if draft:
        summary["draft"].update(sha256=draft["sha256"], screened_behavioral_flip=draft["behavioral_candidate"])
    if draft and list(arms[:2]) == list(ARMS):
        baseline, guided = rows[:2]
        if (baseline["status"] == guided["status"] == "evaluated"
                and baseline["behavioral_candidate"] and baseline["p2p"]
                and guided["behavioral_candidate"] and guided["p2p"]
                and baseline["changed_lines"] and baseline["changed_lines"] == guided["changed_lines"]
                and baseline["denominator_sha256"] == guided["denominator_sha256"]):
            summary["verified_changed_line_delta"] = guided["hit"] - baseline["hit"]
    write_json(output / "pair.json", summary)
    return rows


def report_row(run: Path, instance: str, arm: str) -> dict:
    report_file = run / "report.json"
    usage_file = run / "usage.json"
    usage = json.loads(usage_file.read_text()) if usage_file.exists() else {}
    row = {"instance": instance, "arm": arm, "run": run.name,
           "estimated_cost_usd": usage.get("estimated_cost_usd_without_cache_discount")}
    if not report_file.exists():
        row["status"] = "no_final_report"
        return row
    report = json.loads(report_file.read_text())
    score = report["score"]
    coverage = score["changed_coverage"]
    denominator = sum(len(lines["eligible"]) for lines in coverage.values())
    numerator = sum(len(lines["hit"]) for lines in coverage.values())
    row["draft_target_recovery"] = report.get("draft_target_recovery")
    if "selection_replays" in report:
        row["incumbent_restored"] = len(report["selection_replays"]) > 1 and bool(
            score["behavioral_candidate"] and score["p2p"]["passed"]
        )
    if "api_failure_evidence" in score:
        row["api_failure_evidence"] = score["api_failure_evidence"]
    if selection := report.get("behavioral_selection"):
        row["behavioral_selection"] = {
            "training_edits": len(selection["offered_edits"]),
            "excluded_binding_risks": len(selection.get("excluded_binding_risks", [])),
            "decision_reasons": [d["reason"] for d in selection["decisions"]],
            "trials": len(selection["decisions"]),
            "promotions": sum(d["promoted"] for d in selection["decisions"]),
            "final_reason": report["generation"]["selection_reason"],
        }
    if hardening := report.get("hardening"):
        row["hardening"] = {"trials": len(hardening["attempts"]) - 1,
                            "promotions": sum(bool(a.get("promotion", {}).get("promoted")) for a in hardening["attempts"]),
                            "selected_sha256": hardening["selected_sha256"]}
        if decision := report["generation"]["protocol"].get("adaptive_decision"):
            row["hardening"]["adaptive_decision"] = decision
    row["coverage_scopes"] = {
        metric: {"hit": sum(len(x["hit"]) for x in files.values()),
                 "eligible": sum(len(x["eligible"]) for x in files.values()),
                 "denominator_sha256": denominator_digest(files)} if files is not None else None
        for metric, files in score.get("coverage_scopes", {}).items()
    }
    marginal = [counts.get("marginal_hit") for counts in coverage.values()]
    row["marginal_hit"] = sum(len(x) for x in marginal) if all(x is not None for x in marginal) else None
    row.update(
        status="evaluated", verdict=score.get("verdict"),
        assertion_audit=score.get("assertion_audit", {}).get("status"), raw_flip=score["raw_flip"], stable_flip=score["stable_flip"],
        **reproduction_evidence(score),
        behavioral_candidate=score["behavioral_candidate"], p2p=score["p2p"]["passed"],
        changed_lines=denominator, hit=numerator, denominator_sha256=denominator_digest(coverage),
        candidate_sha256=report.get("candidate_sha256"),
        raw_changed_coverage=numerator / denominator if denominator else None,
    )
    return row


def batch(ids, output, cache, image, model, secrets=None, max_runs=None, budget_usd=None):
    if len(ids) != len(set(ids)):
        raise ValueError("The cohort must have unique instance IDs")
    paid = max_runs is not None
    expected_runs = len(ids) * len(ARMS)
    if paid and expected_runs > max_runs:
        raise ValueError(f"The requested cohort needs {expected_runs} runs, above the supplied run cap")
    reserved = None
    if paid:
        if budget_usd is None or not math.isfinite(budget_usd) or budget_usd <= 0:
            raise ValueError("Paid generation requires a positive approved budget")
        from .provider import Provider

        reserved = Provider.load(model, secrets).reserved_cost_usd(expected_runs)
        if not math.isfinite(reserved) or reserved < 0 or reserved > budget_usd:
            raise ValueError(f"Estimated reservation of ${reserved:.4f} exceeds the budget or is invalid")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"instances": ids, "model": model, "image_reference": image,
                "run_cap": max_runs, "budget_usd": budget_usd, "estimated_reservation_usd": reserved, "arms": list(ARMS), "preflight": {}, "runs": []}

    def save():
        pending = output / "batch.pending"
        pending.write_text(json.dumps(manifest, indent=2) + "\n")
        pending.replace(output / "batch.json")

    save()
    for instance_id in ids:
        try:
            with prepare(cache, Instance.load(instance_id)) as case:
                sandbox = Sandbox(case, image)
                observations = [sandbox.observe(side, b"", "panel") for side in ("base", "head")]
                ready = all(r["status"] == "passed" for r in observations)
                manifest["preflight"][instance_id] = {
                    "status": "ready" if ready else "panel_failed", "observations": observations,
                }
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            manifest["preflight"][instance_id] = {"status": "setup_failed", "error": type(exc).__name__}
        save()
        for arm in ARMS:
            if not paid:
                continue
            run = output / f"{instance_id}-{arm}"
            if manifest["preflight"][instance_id]["status"] == "ready":
                command = [sys.executable, "-m", "evalium.cli", "--cache", str(cache),
                           "--image", image, "--instance", instance_id, "--output", str(run),
                           "pilot", "--model", model]
                if secrets:
                    command.extend(["--secrets-file", str(secrets)])
                if arm == "guided":
                    command.append("--guided")
                subprocess.run(command, check=False)
                row = report_row(run, instance_id, arm)
            else:
                row = {"instance": instance_id, "arm": arm, "status": "preflight_failed"}
            manifest["runs"].append(row)
            save()
    return 0 if all(x["status"] == "ready" for x in manifest["preflight"].values()) else 1
