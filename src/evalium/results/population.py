"""PR-level delivery and resource accounting on the full assigned cohort."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean


def wilson(successes, assigned):
    """Descriptive 95% Wilson score interval for independent assigned PRs."""
    if not assigned:
        return None
    z = 1.959963984540054
    p = successes / assigned
    scale = 1 + z * z / assigned
    middle = (p + z * z / (2 * assigned)) / scale
    delta = z * sqrt((p * (1 - p) + z * z / (4 * assigned)) / assigned) / scale
    return [max(0., middle - delta), min(1., middle + delta)]


def _outcome(row, arm):
    result = row["arms"][arm]
    if result["candidate_passed"]:
        return "delivered"
    if result["status"] == "unobserved":
        return f"unobserved/{row['infrastructure_status']}/{row.get('phase') or 'unknown'}"
    if result["status"] != "evaluated":
        return result["status"]
    if result.get("behavioral_candidate") is True and result.get("p2p") is False:
        return "preexisting_panel_failed"
    return result.get("verdict") or "unclassified_failure"


def population(rows, arm):
    repos = defaultdict(list)
    for row in rows:
        instance = row["instance"]
        repo, sep, issue = instance.rpartition("-")
        repos[repo if sep and issue.isdecimal() else instance].append(row)
    totals = Counter(_outcome(row, arm) for row in rows)
    passed = totals["delivered"]
    strata = {}
    for repo, group in sorted(repos.items()):
        counts = Counter(_outcome(row, arm) for row in group)
        n = len(group)
        strata[repo] = {
            "assigned": n, "delivered": counts["delivered"], "outcomes": dict(counts),
            "rate": counts["delivered"] / n,
            "rate_without_repository": (passed - counts["delivered"]) / (len(rows) - n) if n < len(rows) else None,
        }
    decisions = [r["arms"][arm]["behavioral_selection"] for r in rows if "behavioral_selection" in r["arms"][arm]]
    return {
        "assigned": len(rows), "delivered": passed, "rate": passed / len(rows),
        "wilson_95": wilson(passed, len(rows)), "outcomes": dict(totals), "repositories": strata,
        "repository_macro_rate": mean(s["rate"] for s in strata.values()),
        "selection": {
            "recorded_prs": len(decisions),
            "prs_with_trials": sum(d["trials"] > 0 for d in decisions),
            "prs_with_edits": sum(d["training_edits"] > 0 for d in decisions),
            "prs_with_promotions": sum(d["promotions"] > 0 for d in decisions),
            "decision_reasons": dict(Counter(reason for d in decisions for reason in d.get("decision_reasons", []))),
        },
    }


def token_buckets(usage):
    """Disjoint token counts on the chat endpoint. Reject impossible cache subsets per call."""
    if usage.get("usage_profile", {}).get("cache_breakdown_complete") is False:
        return None
    fields = ("prompt_tokens", "cache_read_tokens", "cache_write_tokens", "completion_tokens")
    calls = usage.get("calls", [])
    if (usage.get("usage_complete") is not True or usage.get("dispatch_count") != len(calls)
            or any(any(type(c.get(k)) is not int or c[k] < 0 for k in fields)
                   or c["cache_read_tokens"] + c["cache_write_tokens"] > c["prompt_tokens"] for c in calls)):
        return None
    totals = {k: sum(c[k] for c in calls) for k in fields}
    if "reported_token_totals" in usage and any(
        (usage.get("reported_token_totals") or {}).get(k) != totals[k] for k in fields
    ):
        return None
    total = totals.pop("prompt_tokens")
    totals["uncached_input_tokens"] = total - totals["cache_read_tokens"] - totals["cache_write_tokens"]
    return {**totals, "dispatch_count": len(calls)}


def stage_totals(rows, stages):
    """Report the shared draft once. Missing telemetry is never interpreted as a free stage."""
    output = {}
    for stage in stages:
        buckets = [r["stage_usage"].get(stage, {}).get("token_buckets") for r in rows]
        measured = [b for b in buckets if b is not None]
        output[stage] = {
            "assigned": len(rows), "measured": len(measured),
            "totals_on_measured": {key: sum(b[key] for b in measured) for key in measured[0]} if measured else None,
        }
    return output
