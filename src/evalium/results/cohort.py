"""Read a persisted Verified cohort and summarize its assigned instances."""

import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from ..artifacts import sha
from ..orchestration.cohort import delivered
from ..scoring.coverage import denominator_digest
from ..scoring.evaluation import reproduction_evidence
from .comparison import compare_arms
from .metrics import (
    SCOPES,
    marginal_credit,
    reproduction_funnel,
    scope_value,
)
from .population import population, stage_totals, token_buckets

REPRODUCTION_EVIDENCE = ("base_failure_kind", "observed_executable", "reverse_behavioral_flip")


def historical_reproduction(case, arm, result):
    """Backfill diagnostic evidence from an exact report, without mutating a prior run."""
    evidence = {field: result.get(field) for field in REPRODUCTION_EVIDENCE}
    if result.get("status") != "evaluated" or all(field in result for field in REPRODUCTION_EVIDENCE):
        return evidence
    path = case / arm / "report.json"
    if not path.is_file():
        return evidence
    report = json.loads(path.read_text())
    score = report.get("score", {})
    if (report.get("instance") != case.name or report.get("generation", {}).get("arm") != arm
            or any(result.get(key) != score.get(key) for key in ("raw_flip", "stable_flip", "behavioral_candidate"))
            or score.get("p2p", {}).get("passed") != result.get("p2p")):
        return evidence
    return reproduction_evidence(score)


def _with_coordinates(case, arm, result, record, model):
    """Recover legacy coordinates only from the same scored candidate and environment."""
    if result.get("denominator_sha256") or not result.get("changed_lines"):
        return result
    path = case / arm / "report.json"
    if not path.is_file():
        return result
    report = json.loads(path.read_bytes())
    generation = report.get("generation", {})
    if (generation.get("arm") != arm or generation.get("model") != model
            or any(not record.get(k) or record[k] != report.get(k)
                   for k in ("instance", "image_id", "base_commit", "patch_sha256", "dataset_revision"))):
        return result
    selected = case / arm / "selected.py"
    if not selected.is_file() or sha(selected.read_bytes()) != report.get("candidate_sha256"):
        return result
    score = report["score"]
    coverage = score.get("changed_coverage", {})
    if (any(result.get(k) != score.get(k) for k in ("raw_flip", "stable_flip", "behavioral_candidate"))
            or result.get("p2p") != score.get("p2p", {}).get("passed")
            or sum(len(c["eligible"]) for c in coverage.values()) != result["changed_lines"]
            or sum(len(c["hit"]) for c in coverage.values()) != result.get("hit")):
        return result
    return {**result, "denominator_sha256": denominator_digest(coverage)}


def action_census(instances, arms):
    census = {}
    for stage in ["draft", *arms]:
        actions = Counter()
        observed = 0
        for row in instances:
            turns = row["stage_usage"].get(stage, {}).get("sdk_turns")
            if turns is None or any("tool_actions" not in turn for turn in turns):
                continue
            observed += 1
            for turn in turns:
                actions.update(turn["tool_actions"])
        census[stage] = {"stages_with_action_telemetry": observed, "assigned": len(instances),
                         "recorded_actions": dict(actions)}
    return census


def summarize(root: Path):
    cohort = json.loads((root / "cohort.json").read_text())
    if "matrix" in cohort:
        from .matrix import summarize_matrix

        return summarize_matrix(root, cohort)
    ids, arms = cohort["instances"], cohort["arms"]
    if not ids or len(ids) != len(set(ids)) or len(arms) != len(set(arms)):
        raise ValueError("Invalid cohort manifest")
    by_instance = []
    statuses = Counter()
    measurements = {arm: [] for arm in arms}
    solved = Counter()
    known_usd = 0.0
    known_adjusted = 0.0
    unknown_adjusted = []
    tokens = Counter()
    unknown_usage = []
    for instance in ids:
        if Path(instance).name != instance:
            raise ValueError("Invalid instance directory")
        case = root / instance
        path = case / "result.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        if record and (record["instance"] != instance or record["dataset_revision"] != cohort["dataset_revision"]):
            raise ValueError(f"Result provenance differs for {instance}")
        runs = {run["arm"]: run for run in record.get("runs", [])}
        if any(run.get("instance", instance) != instance for run in runs.values()):
            raise ValueError(f"Arm belongs to a different instance for {instance}")
        if len(runs) != len(record.get("runs", [])) or runs.keys() - set(arms):
            raise ValueError(f"Unexpected or duplicate arm for {instance}")
        status = record.get("status", "not_started")
        phase = record.get("phase")
        if status == "ready" and phase != "complete":
            status = "in_progress"
        statuses[status] += 1
        row = {"instance": instance, "issue_has_python_test_definition": record.get("issue_has_python_test_definition"),
               "base_commit": record.get("base_commit"), "patch_sha256": record.get("patch_sha256"),
               "panel": record.get("panel"), "preflight_sha256": record.get("preflight_sha256"),
               "infrastructure_status": status, "phase": phase, "image_id": record.get("image_id"),
               "error_type": record.get("error_type"), "seconds": record.get("seconds"), "arms": {}}
        if "conversation_cause" in record:
            row["conversation_cause"] = record["conversation_cause"]
        if "conversation_errors" in record:
            row["conversation_errors"] = record["conversation_errors"]
        row["stage_usage"] = {}
        if phase == "paired_generation" or runs:
            for stage in ["draft", *arms]:
                usage_path = case / stage / "usage.json"
                if not usage_path.exists():
                    if stage in runs and runs[stage].get("status") == "no_shared_draft":
                        continue
                    unknown_usage.append([instance, stage])
                    unknown_adjusted.append([instance, stage])
                    continue
                usage = json.loads(usage_path.read_text())
                if usage["model"] != cohort["model"]:
                    raise ValueError(f"Model differs for {instance}/{stage}")
                fields = ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
                counts = usage.get("reported_token_totals")
                if counts is None:
                    counts = {field: sum(call.get(field, 0) for call in usage.get("calls", [])) for field in fields}
                if any(type(n) is not int or n < 0 for n in counts.values()):
                    raise ValueError(f"Invalid token telemetry for {instance}/{stage}")
                tokens.update(counts)
                cost = usage.get("estimated_cost_usd_without_cache_discount")
                adjusted = usage.get("estimated_cost_usd_with_cache_rates")
                subtotal = usage.get("reported_subtotal_usd_without_cache_discount", cost)
                if any(v is not None and (not math.isfinite(v) or v < 0) for v in (cost, adjusted, subtotal)):
                    raise ValueError(f"Invalid usage estimate for {instance}/{stage}")
                if cost is None:
                    unknown_usage.append([instance, stage])
                if adjusted is None:
                    unknown_adjusted.append([instance, stage])
                known_usd += subtotal or 0
                known_adjusted += adjusted or 0
                row["stage_usage"][stage] = {"tokens": counts, "token_buckets": token_buckets(usage),
                    "dispatch_count": usage.get("dispatch_count"),
                    "sdk_turns": usage.get("sdk_turns"),
                    "recorded_responses": len(usage.get("calls", [])), "usage_complete": usage.get("usage_complete"),
                    "blocked_reason": usage.get("blocked_reason"), "undiscounted_estimate_usd": cost,
                    "cache_adjusted_estimate_usd": adjusted}
                if "usage_profile" in usage:
                    row["stage_usage"][stage]["usage_profile"] = usage["usage_profile"]
                if "skip_reason" in usage:
                    row["stage_usage"][stage]["skip_reason"] = usage["skip_reason"]
                if usage.get("usage_complete") is False and isinstance(usage.get("dispatch_count"), int):
                    row["stage_usage"][stage]["dispatches_without_usage"] = max(
                        0, usage["dispatch_count"] - len(usage.get("calls", []))
                    )
        for arm in arms:
            result = _with_coordinates(case, arm, runs.get(arm, {}), record, cohort["model"])
            valid = delivered(result)
            solved[arm] += valid
            coverage = result.get("raw_changed_coverage") if valid else None
            if coverage is not None:
                if (type(coverage) not in (int, float) or not 0 <= coverage <= 1
                        or type(result.get("changed_lines")) is not int or result["changed_lines"] <= 0
                        or ("hit" in result and result["hit"] / result["changed_lines"] != coverage)):
                    raise ValueError(f"Inconsistent changed-line coverage for {instance}/{arm}")
                measurements[arm].append(coverage)
            marginal, reason = marginal_credit(record, result, valid)
            row["arms"][arm] = {"status": result.get("status", "unobserved"), "candidate_passed": valid,
                                "verdict": result.get("verdict"), "assertion_audit": result.get("assertion_audit"),
                                **{field: result.get(field) for field in (
                                    "raw_flip", "stable_flip", "behavioral_candidate", "p2p", "denominator_sha256",
                                )},
                                **historical_reproduction(case, arm, result),
                                **{field: result[field] for field in ("incumbent_restored", "api_failure_evidence",
                                                                   "behavioral_selection", "hardening")
                                   if field in result},
                                "coverage_scopes": result.get("coverage_scopes", {}), "marginal_fraction": marginal,
                                "draft_target_recovery": result.get("draft_target_recovery"),
                                "marginal_status": reason, "covered_fraction": coverage, "eligible": result.get("changed_lines")}
        by_instance.append(row)
    marginal = {}
    scoped = {}
    for arm in arms:
        results = [r["arms"][arm] for r in by_instance]
        scoped[arm] = {}
        for metric in SCOPES:
            observed = [value for row in results if (value := scope_value(row, metric)) is not None]
            scoped[arm][metric] = {"measurable_valid_candidates": len(observed), "assigned": len(ids),
                                   "conditional_mean": mean(observed) if observed else None}
        values = [r["marginal_fraction"] for r in results if r["marginal_fraction"] is not None]
        marginal[arm] = {"assigned": len(ids), "measurable": len(values),
                         "mean_credited_marginal_fraction": mean(values) if values else None,
                         "status_counts": dict(Counter(r["marginal_status"] for r in results))}
    return {"cohort": cohort, "provisional_marginal_coverage": marginal, "coverage_scopes": scoped,
            "reproduction_funnel": {arm: reproduction_funnel([r["arms"][arm] for r in by_instance]) for arm in arms},
            "delivery_by_pr": {arm: population(by_instance, arm) for arm in arms},
            "stage_token_accounting": stage_totals(by_instance, ["draft", *arms]),
            "sdk_action_census": action_census(by_instance, arms),
            "intended_instances": len(ids), "infrastructure_counts": dict(statuses),
            "arms": {arm: {"candidate_and_p2p": solved[arm], "intended": len(ids),
                           "eligible_coverage_count": len(measurements[arm]),
                           "mean_coverage_among_valid_candidates": mean(measurements[arm]) if measurements[arm] else None}
                     for arm in arms}, "comparisons": compare_arms(by_instance, arms),
            "reported_token_totals": dict(tokens), "known_cache_adjusted_estimate_usd": known_adjusted,
            "missing_cache_adjusted_estimates": unknown_adjusted, "known_estimated_usd": known_usd, "missing_usage_records": unknown_usage, "instances": by_instance}
