"""Run paired generation serially, preserving the denominator and failures."""
import json
import math
from pathlib import Path
import subprocess
import sys

from .observability import span
from .case import Instance, prepare, sha
from .evaluation import reproduction_evidence
from .sandbox import Sandbox
from .artifacts import write_json

ARMS = ("baseline", "guided")
MATCHED_CALLS = 6


def generation_arms(*, contrast=False, judge=False, refinement_protocol="legacy", writer_interventions=()):
    arms = list(ARMS)
    if refinement_protocol == "historical":
        arms.extend(("repair", "review"))
    if contrast:
        arms.append("contrast")
    if judge:
        arms.append("judge")
    if "coverage_context" in writer_interventions:
        arms.append("guided_context")
    return arms


def run_paired(sandbox, provider, output, provenance, *, contrast=False, contrast_mode="condition", judge=False,
               base_examples=True, prompt_profile="testing", evidence_router=None, refinement_protocol="legacy",
               preflight_head=None, calls_per_stage=MATCHED_CALLS, draft_access_context=False, feedback_policy=None,
               writer_interventions=(), reverse_guided=False):
    from .agent import generate_pair, select_candidate
    from .generation.final_selection import qualified, relaunch_incumbent, score_screened
    from .generation.selection import target_recovery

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
    if reverse_guided and "guided_context" in order:
        standard, annotated = order.index("guided"), order.index("guided_context")
        order[standard], order[annotated] = order[annotated], order[standard]
    histories = generate_pair(sandbox, provider, output, order, contrast_mode, preflight_head=preflight_head,
                              base_examples=base_examples, prompt_profile=prompt_profile, evidence_router=evidence_router,
                              draft_access_context=draft_access_context, **study)
    rows = []
    for arm in arms:
        run = output / arm
        if arm not in histories:
            rows.append({"arm": arm, "status": "no_shared_draft"})
            continue
        hardening = None
        if arm == "judge" and refinement_protocol == "hardening":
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
            if "qualified_fallback" in writer_interventions and hardening is None and not qualified(score):
                restored, selection_replays = relaunch_incumbent(
                    sandbox, run, histories[arm], selected, score, prefer_revision_on_tie=contrast or matched
                )
                if restored is not None:
                    selected, candidate, score = restored
                    reason = "qualified_incumbent_after_final_replay"
            fields.update(behavioral_candidate=score["behavioral_candidate"], p2p=score["p2p"]["passed"],
                          verdict=score.get("verdict"))
        (run / "selected.py").write_bytes(candidate)
        recovery = target_recovery(histories["baseline"][0], score, protocol)
        report = {
            **provenance, "draft_target_recovery": recovery,
            "candidate_sha256": selected["sha256"],
            "generation": {"model": provider.model, "guided": arm != "baseline", "arm": arm,
                           "base_examples": base_examples, "evidence_router": evidence_router,
                           "prefer_revision_on_equal_coverage": contrast or matched,
                           "selected": selected["artifact"], "selection_reason": reason,
                           "behavior": selected["behavior"], "protocol": protocol},
            "score": score,
        }
        if arm == "judge" and refinement_protocol in {"probe", "repair_probe"}:
            from .generation.review_probes import conversion
            report["review_conversion"] = conversion(sandbox, run, histories[arm], selected)
        if selection_replays is not None:
            report["selection_replays"] = selection_replays
        if hardening is not None:
            report["hardening"] = hardening
        (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        row = report_row(run, provenance["instance"], arm)
        row["coverage_feedback_shown"] = bool(protocol["uncovered_changed_lines_shown"] or protocol.get("uncovered_changed_branches_shown"))
        rows.append(row)
    draft_usage = json.loads((output / "draft" / "usage.json").read_text())
    summary = {"instance": provenance["instance"], "draft": {
        "estimated_cost_usd": draft_usage["estimated_cost_usd_without_cache_discount"],
        "calls": len(draft_usage["calls"]),
    }, "runs": rows}
    if "guided_context" in arms:
        summary["refinement_order"] = order
    if refinement_protocol == "repair_probe":
        summary["shared_repair"] = json.loads((output / "draft" / "shared-repair.json").read_bytes())
    if histories:
        draft = histories["baseline"][0]
        summary["draft"].update(sha256=draft["sha256"], screened_behavioral_flip=draft["behavioral_candidate"])
        baseline, guided = rows[:2]
        if (baseline["behavioral_candidate"] and baseline["p2p"]
                and guided["behavioral_candidate"] and guided["p2p"]
                and baseline["changed_lines"] and baseline["changed_lines"] == guided["changed_lines"]):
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
    if hardening := report.get("hardening"):
        row["hardening"] = {"trials": len(hardening["attempts"]) - 1,
                            "promotions": sum(bool(a.get("promotion", {}).get("promoted")) for a in hardening["attempts"]),
                            "selected_sha256": hardening["selected_sha256"]}
    row["coverage_scopes"] = {
        metric: {"hit": sum(len(x["hit"]) for x in files.values()),
                 "eligible": sum(len(x["eligible"]) for x in files.values()),
                 "denominator_sha256": sha(json.dumps({path: sorted(x["eligible"]) for path, x in files.items()},
                                                      sort_keys=True).encode())} if files is not None else None
        for metric, files in score.get("coverage_scopes", {}).items()
    }
    marginal = [counts.get("marginal_hit") for counts in coverage.values()]
    row["marginal_hit"] = sum(len(x) for x in marginal) if all(x is not None for x in marginal) else None
    row.update(
        status="evaluated", verdict=score.get("verdict"),
        assertion_audit=score.get("assertion_audit", {}).get("status"), raw_flip=score["raw_flip"], stable_flip=score["stable_flip"],
        **reproduction_evidence(score),
        behavioral_candidate=score["behavioral_candidate"], p2p=score["p2p"]["passed"],
        changed_lines=denominator, hit=numerator,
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
