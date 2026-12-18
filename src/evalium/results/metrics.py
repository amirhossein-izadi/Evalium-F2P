"""Coverage and reproduction statistics for benchmark results."""

import math
from collections import Counter
from statistics import mean

from ..scoring.coverage import denominator_digest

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
            if (x.get("denominator_sha256") and x["denominator_sha256"] == y.get("denominator_sha256")
                    and x["eligible"] == y["eligible"]):
                differences.append(right - left)
        summary[metric] = {"comparable_valid_pairs": len(differences),
                           "mean_paired_delta": mean(differences) if differences else None}
    return summary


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
    if result.get("denominator_sha256") and result["denominator_sha256"] != denominator_digest(panel["changed_lines"]):
        return None, "candidate_panel_coordinates_differ"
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


def reproduction_funnel(rows):
    matched = [row for row in rows if row["observed_executable"] is True]
    counts = Counter(row["base_failure_kind"] or "unclassified" for row in rows if row["stable_flip"] is True)
    return {
        "assigned": len(rows),
        "raw_flips": sum(row["raw_flip"] is True for row in rows),
        "stable_flips": sum(row["stable_flip"] is True for row in rows),
        "behavioral_flips": sum(row["behavioral_candidate"] is True for row in rows),
        "behavioral_f2p_and_p2p": sum(row["candidate_passed"] for row in rows),
        "reverse_behavioral_flips": sum(row["reverse_behavioral_flip"] is True for row in rows),
        "reverse_flip_evidence_unavailable": sum(row["reverse_behavioral_flip"] is None for row in rows),
        "flip_evidence_unavailable": sum(row["raw_flip"] is None for row in rows),
        "stable_nonbehavioral_flips": sum(row["stable_flip"] is True and row["behavioral_candidate"] is False for row in rows),
        "stable_base_failure_kinds": dict(counts),
        "observed_executable": len(matched),
        "executability_unavailable": sum(row["observed_executable"] is None for row in rows),
        "f2p_and_p2p_among_executable": sum(row["candidate_passed"] for row in matched),
        "conditional_f2p_and_p2p_rate": mean(row["candidate_passed"] for row in matched) if matched else None,
    }
