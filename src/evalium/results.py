"""Summarize an intended Verified cohort, including its missing results."""
from collections import Counter
from itertools import combinations
import math
import json
from pathlib import Path
from statistics import mean

SCOPES = ("changed_branches", "test_body_changed_lines", "test_body_changed_branches")


def scope_value(arm, metric):
    row = arm.get("coverage_scopes", {}).get(metric)
    if not arm["candidate_passed"] or not row or not row["eligible"]:
        return None
    if not 0 <= row["hit"] <= row["eligible"]:
        raise ValueError(f"Invalid coverage counts for {metric}")
    return row["hit"] / row["eligible"]


def paired_scopes(pairs):
    summary = {}
    for metric in SCOPES:
        differences = []
        for a, b in pairs:
            left, right = scope_value(a, metric), scope_value(b, metric)
            if left is None or right is None:
                continue
            x, y = a["coverage_scopes"][metric], b["coverage_scopes"][metric]
            if x.get("denominator_sha256") and x["denominator_sha256"] == y.get("denominator_sha256"):
                differences.append(right - left)
        summary[metric] = {"comparable_valid_pairs": len(differences),
                           "mean_paired_delta": mean(differences) if differences else None}
    return summary


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def marginal_credit(record, result, valid):
    if result.get("status") not in {"evaluated", "no_shared_draft"}:
        return None, "unobserved"
    panel = next((ob for ob in record.get("preflight", []) if ob.get("revision") == "head"), {})
    if panel.get("status") != "passed" or not panel.get("coverage_measured", True) or "changed_lines" not in panel:
        return None, "panel_coverage_unavailable"
    denominator = sum(len(counts["eligible"]) for counts in panel["changed_lines"].values())
    if not denominator:
        return None, "no_executable_changed_lines"
    if not valid:
        return 0.0, "evaluated_without_valid_candidate"
    hits = result.get("marginal_hit")
    if result.get("changed_lines") != denominator or hits is None or not 0 <= hits <= denominator:
        return None, "candidate_coverage_unavailable"
    return hits / denominator, "measured"


def paired_flip_statistics(cells):
    """Two-sided exact McNemar test, conditional on the observed discordant PRs."""
    left, right = cells["left_only"], cells["right_only"]
    discordant = left + right
    paired = discordant + cells["both"] + cells["neither"]
    tail = sum(math.comb(discordant, i) for i in range(min(left, right) + 1))
    return {"evaluated_pairs": paired, "discordant_pairs": discordant,
            "right_minus_left_candidate_rate": (right - left) / paired if paired else None,
            "exact_mcnemar_p": min(1.0, 2 * tail / (1 << discordant)) if paired else None}


def summarize(root: Path):
    cohort = json.loads((root / "cohort.json").read_text())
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
        if len(runs) != len(record.get("runs", [])) or runs.keys() - set(arms):
            raise ValueError(f"Unexpected or duplicate arm for {instance}")
        status = record.get("status", "not_started")
        phase = record.get("phase")
        if status == "ready" and phase != "complete":
            status = "in_progress"
        statuses[status] += 1
        row = {"instance": instance, "issue_has_python_test_definition": record.get("issue_has_python_test_definition"),
               "infrastructure_status": status, "phase": phase, "image_id": record.get("image_id"),
               "error_type": record.get("error_type"), "seconds": record.get("seconds"), "arms": {}}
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
                row["stage_usage"][stage] = {"tokens": counts, "dispatch_count": usage.get("dispatch_count"),
                    "sdk_turns": usage.get("sdk_turns"),
                    "recorded_responses": len(usage.get("calls", [])), "usage_complete": usage.get("usage_complete"),
                    "blocked_reason": usage.get("blocked_reason"), "undiscounted_estimate_usd": cost,
                    "cache_adjusted_estimate_usd": adjusted}
        for arm in arms:
            result = runs.get(arm, {})
            valid = bool(result.get("behavioral_candidate") and result.get("p2p"))
            solved[arm] += valid
            coverage = result.get("raw_changed_coverage") if valid else None
            if coverage is not None:
                measurements[arm].append(coverage)
            marginal, reason = marginal_credit(record, result, valid)
            row["arms"][arm] = {"status": result.get("status", "unobserved"), "candidate_passed": valid,
                                "verdict": result.get("verdict"), "assertion_audit": result.get("assertion_audit"),
                                "coverage_scopes": result.get("coverage_scopes", {}), "marginal_fraction": marginal,
                                "draft_target_recovery": result.get("draft_target_recovery"),
                                "marginal_status": reason, "covered_fraction": coverage, "eligible": result.get("changed_lines")}
        by_instance.append(row)
    comparisons = []
    for left, right in combinations(arms, 2):
        cells = Counter()
        deltas, marginal_deltas = [], []
        pairs = []
        for row in by_instance:
            a, b = [row["arms"][arm] for arm in (left, right)]
            if a.get("marginal_fraction") is not None and b.get("marginal_fraction") is not None:
                marginal_deltas.append(b["marginal_fraction"] - a["marginal_fraction"])
            if a["status"] != "evaluated" or b["status"] != "evaluated":
                cells["missing_or_unevaluated"] += 1
                continue
            key = {(True, True): "both", (False, False): "neither",
                   (True, False): "left_only", (False, True): "right_only"}
            cells[key[a["candidate_passed"], b["candidate_passed"]]] += 1
            pairs.append((a, b))
            if (a["covered_fraction"] is not None and b["covered_fraction"] is not None
                    and a["eligible"] == b["eligible"]):
                deltas.append(b["covered_fraction"] - a["covered_fraction"])
        comparisons.append({"left": left, "right": right, "pair_counts": dict(cells), **paired_flip_statistics(cells),
                            "paired_coverage_scopes": paired_scopes(pairs),
                            "measurable_marginal_pairs": len(marginal_deltas),
                            "mean_paired_marginal_delta": mean(marginal_deltas) if marginal_deltas else None,
                            "comparable_coverage_pairs": len(deltas),
                            "mean_paired_coverage_delta": mean(deltas) if deltas else None})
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
            "intended_instances": len(ids), "infrastructure_counts": dict(statuses),
            "arms": {arm: {"candidate_and_p2p": solved[arm], "intended": len(ids),
                           "eligible_coverage_count": len(measurements[arm]),
                           "mean_coverage_among_valid_candidates": mean(measurements[arm]) if measurements[arm] else None}
                     for arm in arms}, "comparisons": comparisons,
            "reported_token_totals": dict(tokens), "known_cache_adjusted_estimate_usd": known_adjusted,
            "missing_cache_adjusted_estimates": unknown_adjusted, "known_estimated_usd": known_usd, "missing_usage_records": unknown_usage, "instances": by_instance}


def compare_models(models):
    """Match models on the same assigned PR and intervention within an experiment."""
    comparisons = []
    for (left, first), (right, second) in combinations(models.items(), 2):
        if first["cohort"].get("protocol_revision") != second["cohort"].get("protocol_revision"):
            raise ValueError("Model comparison requires identical generation protocol revisions")
        if first["cohort"].get("base_examples") != second["cohort"].get("base_examples"):
            raise ValueError("Model comparison requires the same base-example tool setting")
        if first["cohort"].get("evidence_router") != second["cohort"].get("evidence_router"):
            raise ValueError("Model comparison requires matching auxiliary decision models")
        if first["cohort"].get("prompts") != second["cohort"].get("prompts"):
            raise ValueError("Model comparison requires matching prompt profiles and asset digests")
        if first["cohort"].get("contrast_mode") != second["cohort"].get("contrast_mode"):
            raise ValueError("Model comparison requires matching contrast modes")
        if first["cohort"].get("refinement_protocol") != second["cohort"].get("refinement_protocol"):
            raise ValueError("Model comparison requires matching refinement protocols")
        if first["cohort"].get("review_protocol") != second["cohort"].get("review_protocol"):
            raise ValueError("Model comparison requires matching reviewer budgets and draft settings")
        if first["cohort"].get("model_settings") != second["cohort"].get("model_settings"):
            raise ValueError("Model comparison requires matching model settings")
        if first["cohort"].get("dataset_revision") != second["cohort"].get("dataset_revision"):
            raise ValueError("Model comparison requires matching dataset revisions")
        if (first["cohort"]["instances"] != second["cohort"]["instances"] or
                first["cohort"]["arms"] != second["cohort"]["arms"]):
            raise ValueError("Model comparison requires identical cohorts and interventions")
        right_rows = {r["instance"]: r for r in second["instances"]}
        for arm in first["cohort"]["arms"]:
            cells = Counter()
            deltas = []
            pairs = []
            for row in first["instances"]:
                partner = right_rows[row["instance"]]
                a, b = row["arms"][arm], partner["arms"][arm]
                if a["status"] != "evaluated" or b["status"] != "evaluated":
                    cells["missing_or_unevaluated"] += 1
                    continue
                if not row.get("image_id") or row["image_id"] != partner.get("image_id"):
                    cells["incomparable_environment"] += 1
                    continue
                pairs.append((a, b))
                if a["candidate_passed"] == b["candidate_passed"]:
                    cells["both" if a["candidate_passed"] else "neither"] += 1
                else:
                    cells["left_only" if a["candidate_passed"] else "right_only"] += 1
                if (a["covered_fraction"] is not None and b["covered_fraction"] is not None
                        and a["eligible"] == b["eligible"]):
                    deltas.append(b["covered_fraction"] - a["covered_fraction"])
            comparisons.append({"left": left, "right": right, "arm": arm, "assigned": len(first["instances"]),
                                "counts": dict(cells), **paired_flip_statistics(cells), "paired_coverage_scopes": paired_scopes(pairs),
                                "comparable_coverage_pairs": len(deltas),
                                "mean_paired_coverage_delta": mean(deltas) if deltas else None})
    return comparisons
