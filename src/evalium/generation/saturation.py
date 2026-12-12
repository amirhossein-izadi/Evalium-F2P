"""Avoid revisions that cannot win under strict coverage dominance."""

from ..artifacts import write_json
from ..case import sha
from ..sandbox import reference_verdict
from .selection import head_coverage

INTERVENTION = "skip_saturated"
REASON = "no_possible_strict_coverage_gain"


def saturated(attempt):
    """Require a measured nonempty scope, both screening repeats and no misses."""
    if not attempt["behavioral_candidate"]:
        return False
    observations = attempt["observations"]
    if sorted(row["revision"] for row in observations) != ["base", "base", "head", "head"]:
        return False
    if not reference_verdict(observations, None)["behavioral_candidate"]:
        return False
    lines = head_coverage(attempt)
    arcs = head_coverage(attempt, branches=True)
    return bool(lines and arcs and (lines[0] or arcs[0]) and lines[0] == lines[1] and arcs[0] == arcs[1])


def skipped_usage(model):
    return {
        "model": model, "skip_reason": REASON, "sdk_turns": [], "calls": [], "chat_dispatches": [],
        "dispatch_count": 0, "usage_complete": True, "estimated_cost_usd_without_cache_discount": 0,
        "estimated_cost_usd_with_cache_rates": 0,
        "reported_token_totals": dict.fromkeys(("prompt_tokens", "completion_tokens", "cache_read_tokens",
                                              "cache_write_tokens", "reasoning_tokens"), 0),
    }


def record_skip(stage, draft, model):
    """The ordinary independent final score and P2P still run for each arm."""
    stage.mkdir()
    if draft.anchor_name != "candidate-1.py" or sha(draft.source) != draft.candidate["sha256"]:
        raise ValueError("Invalid shared draft for skipped refinement")
    (stage / draft.anchor_name).write_bytes(draft.source)
    write_json(stage / "screening.json", [draft.candidate])
    write_json(stage / "usage.json", skipped_usage(model))
    write_json(stage / "protocol.json", {
        **draft.provenance, "arm": stage.name, "draft_sha256": draft.candidate["sha256"],
        "skip_reason": REASON, "common_coverage_targets": draft.targets,
        "uncovered_changed_lines_shown": [], "uncovered_changed_branches_shown": [],
    })
    return [draft.candidate]
