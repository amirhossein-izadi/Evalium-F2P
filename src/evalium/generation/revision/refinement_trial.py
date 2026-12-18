"""Matched extra turn after a real revision, within the original dispatch ceiling."""

from ...config.arms import EXTRA_ARMS as EXTRA_ARMS, validate_trial as validate_trial
from ..prompts import refinement
from ..prompts.rendering import assertion_guidance, final_submission_guidance
from ..candidates.selection import coverage_targets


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
