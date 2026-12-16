"""Compare models on matching cohort settings and observations."""

from collections import Counter
from itertools import combinations
from statistics import mean

from .metrics import paired_flip_statistics, paired_scopes

_MATCHED_SETTINGS = (
    ("evidence_schema", "Model comparison requires identical evidence schemas"),
    ("protocol_revision", "Model comparison requires identical generation protocol revisions"),
    ("base_examples", "Model comparison requires the same base-example tool setting"),
    ("evidence_router", "Model comparison requires matching auxiliary decision models"),
    ("draft_access_context", "Model comparison requires the same draft access treatment"),
    ("writer_interventions", "Model comparison requires the same writer interventions"),
    ("feedback_policy", "Model comparison requires the same screening feedback policy"),
    ("prompts", "Model comparison requires matching prompt profiles, asset digests and writer tool digests"),
    ("contrast_mode", "Model comparison requires matching contrast modes"),
    ("refinement_protocol", "Model comparison requires matching refinement protocols"),
    ("review_protocol", "Model comparison requires matching reviewer budgets and draft settings"),
    ("model_settings", "Model comparison requires matching model settings"),
    ("writer_settings", "Model comparison requires matching writer settings"),
    ("sandbox", "Model comparison requires matching sandbox settings"),
    ("image_source", "Model comparison requires matching image sources"),
    ("build_inputs_sha256", "Model comparison requires matching build dependency locks"),
    ("dataset_revision", "Model comparison requires matching dataset revisions"),
)


def _check_matching_cohorts(first, second):
    for field, message in _MATCHED_SETTINGS:
        if first.get(field) != second.get(field):
            raise ValueError(message)
    if first["instances"] != second["instances"] or first["arms"] != second["arms"]:
        raise ValueError("Model comparison requires identical cohorts and interventions")


def _index(study):
    expected = study["cohort"]["instances"]
    arms = study["cohort"]["arms"]
    rows = {r["instance"]: r for r in study["instances"]}
    if (len(rows) != len(study["instances"]) or len(set(expected)) != len(expected)
            or set(expected) != rows.keys() or len(set(arms)) != len(arms)
            or any(set(row["arms"]) != set(arms) for row in rows.values())):
        raise ValueError("Comparison requires exactly one row per assigned PR and arm")
    return rows


def _same_lines(a, b):
    return (a.get("covered_fraction") is not None and b.get("covered_fraction") is not None
            and a.get("eligible") and a["eligible"] == b.get("eligible")
            and a.get("denominator_sha256") and a["denominator_sha256"] == b.get("denominator_sha256"))


def _delivery_pairs(rows):
    # The operational estimand is delivery on all assignments, even when
    # one arm failed to produce a candidate. Keep observed-only results too.
    cells = Counter()
    keys = {(True, True): "both", (False, False): "neither",
            (True, False): "left_only", (False, True): "right_only"}
    for left, right in rows:
        delivered = tuple(r["status"] == "evaluated" and r["candidate_passed"] is True for r in (left, right))
        cells[keys[delivered]] += 1
    n = sum(cells.values())
    return {"assigned": n, "counts": dict(cells),
            "right_minus_left_delivery_rate": (cells["right_only"] - cells["left_only"]) / n if n else None}


def compare_arms(by_instance, arms):
    """Compare interventions within a single cohort."""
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
            if _same_lines(a, b):
                deltas.append(b["covered_fraction"] - a["covered_fraction"])
        delivery = _delivery_pairs((r["arms"][left], r["arms"][right]) for r in by_instance)
        comparisons.append({"left": left, "right": right, "all_assigned_delivery": delivery,
                            "pair_counts": dict(cells), **paired_flip_statistics(cells),
                            "paired_coverage_scopes": paired_scopes(pairs),
                            "measurable_marginal_pairs": len(marginal_deltas),
                            "mean_paired_marginal_delta": mean(marginal_deltas) if marginal_deltas else None,
                            "comparable_coverage_pairs": len(deltas),
                            "mean_paired_coverage_delta": mean(deltas) if deltas else None})
    return comparisons


def compare_models(models):
    """Match models on the same assigned PR and intervention within an experiment."""
    comparisons = []
    for (left, first), (right, second) in combinations(models.items(), 2):
        _check_matching_cohorts(first["cohort"], second["cohort"])
        left_rows, right_rows = _index(first), _index(second)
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
                if not row.get("image_id") or any(row.get(k) != partner.get(k) for k in (
                        "image_id", "base_commit", "patch_sha256", "panel", "preflight_sha256")):
                    cells["incomparable_environment"] += 1
                    continue
                pairs.append((a, b))
                if a["candidate_passed"] == b["candidate_passed"]:
                    cells["both" if a["candidate_passed"] else "neither"] += 1
                else:
                    cells["left_only" if a["candidate_passed"] else "right_only"] += 1
                if _same_lines(a, b):
                    deltas.append(b["covered_fraction"] - a["covered_fraction"])
            delivery = _delivery_pairs((row["arms"][arm], right_rows[key]["arms"][arm])
                                       for key, row in left_rows.items())
            comparisons.append({"left": left, "right": right, "arm": arm, "assigned": len(first["instances"]),
                                "all_assigned_delivery": delivery,
                                "counts": dict(cells), **paired_flip_statistics(cells), "paired_coverage_scopes": paired_scopes(pairs),
                                "comparable_coverage_pairs": len(deltas),
                                "mean_paired_coverage_delta": mean(deltas) if deltas else None})
    return comparisons
