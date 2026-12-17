"""Matched extra turn after a real revision, within the original dispatch ceiling."""

from .prompts import refinement
from .prompts.rendering import assertion_guidance, final_submission_guidance
from .selection import coverage_targets

EXTRA_ARMS = ("guided_refresh", "guided_assertions")


def validate_trial(flags, protocol, arms):
    scenarios = {"scenario_extension", "preserve_on_gain"}.intersection(flags)
    if scenarios and (
        len(scenarios) != 1 or protocol != "matched" or set(arms) != {"baseline", "guided"} or len(arms) != 2
        or {"paired_refinement", "check_test", "paired_focus", "coverage_context"}.intersection(flags)
    ):
        raise ValueError("Choose only one of scenario_extension and preserve_on_gain, with matched baseline/guided only")
    if "paired_refinement" not in flags:
        if set(EXTRA_ARMS).intersection(arms):
            raise ValueError("Experimental forks require paired_refinement")
        return
    expected = {"baseline", "guided", *EXTRA_ARMS}
    if (protocol != "matched" or len(arms) != len(expected) or set(arms) != expected
            or "focused_refinement" in flags):
        raise ValueError("paired_refinement requires four full-history matched forks only")


def continuation(arm, attempts, *, completed, used, ceiling, final_submission):
    """Record eligibility separately from whether fresh targets could be shown."""
    remaining = ceiling - used
    record = {"dispatches_before": used, "remaining": remaining}
    if not completed or remaining <= 0:
        return {**record, "status": "turn_stopped" if not completed else "budget_spent"}
    if len(attempts) != 2:
        return {**record, "status": "no_single_revision"}
    latest = attempts[-1]
    if latest["sha256"] == attempts[0]["sha256"]:
        return {**record, "status": "duplicate"}
    lines, branches = [], []
    if arm == "guided_refresh":
        targets = coverage_targets(latest)
        lines = targets["lines"]["targets"]
        branches = targets["branches"]["targets"]
        record["basis"] = {kind: row["basis"] for kind, row in targets.items()}
    prompt = refinement(arm, lines, branches, [], [])
    if arm == "guided_assertions":
        prompt += "\n" + assertion_guidance()
    if final_submission:
        prompt += "\n" + final_submission_guidance(remaining)
    return {**record, "status": "requested", "revision_sha256": latest["sha256"],
            "lines": lines, "branches": branches, "prompt": prompt}
