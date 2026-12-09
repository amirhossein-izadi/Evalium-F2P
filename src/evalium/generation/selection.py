"""Coverage feedback and shared candidate selection policy for every arm."""
from ..coverage import stable_coverage


def head_coverage(attempt, *, branches=False):
    """Use execution during the test body when the worker supplies that scope."""
    heads = [r for r in attempt["observations"] if r["revision"] == "head"]
    metric = "changed_branches" if branches else "changed_lines"
    scoped = "test_body_" + metric
    if any(scoped in r or "test_body_coverage_measured" in r for r in heads):
        metric = scoped
    return _scope_points(heads, metric)


def _scope_points(heads, metric):
    branches = metric.endswith("_branches")
    stable = stable_coverage(heads, metric)
    if stable is None:
        return None
    def points(field):
        return {(path, tuple(n) if branches else n) for path, counts in stable.items() for n in counts[field]}
    return points("eligible"), points("hit")


def branch_feedback(attempt):
    coverage = head_coverage(attempt, branches=True)
    if not attempt["behavioral_candidate"] or coverage is None:
        return []
    eligible, hit = coverage
    return [{"file": p, "from": a, "to": b} for p, (a, b) in sorted(eligible - hit)[:2]]


def coverage_feedback(attempt):
    coverage = head_coverage(attempt)
    if not attempt["behavioral_candidate"] or coverage is None:
        return None
    eligible, hit = coverage
    return [{"file": path, "line": line} for path, line in sorted(eligible - hit)[:3]]


def select_candidate(attempts, *, prefer_revision_on_tie=False):
    accepted = [attempt for attempt in attempts if attempt["behavioral_candidate"]]
    if not accepted:
        return attempts[-1], "last_unsuccessful"
    selected = accepted[0]
    reason = "first_behavioral_flip"
    for revision in accepted[1:]:
        before, after = head_coverage(selected), head_coverage(revision)
        if before is None or after is None or before[0] != after[0] or not before[1] <= after[1]:
            continue
        old_arcs = head_coverage(selected, branches=True)
        new_arcs = head_coverage(revision, branches=True)
        if old_arcs is not None or new_arcs is not None:
            if old_arcs is None or new_arcs is None or old_arcs[0] != new_arcs[0] or not old_arcs[1] <= new_arcs[1]:
                continue
        if before[1] < after[1]:
            selected, reason = revision, "behavioral_flip_with_additional_changed_lines"
        elif old_arcs != new_arcs:
            selected, reason = revision, "behavioral_flip_with_additional_changed_branches"
        elif prefer_revision_on_tie:
            selected, reason = revision, "behavioral_revision_with_equal_changed_coverage"
    return selected, reason


def target_recovery(draft, final, protocol):
    """Score common draft holes on independent replays, including the blind baseline."""
    result = {}
    for kind, field, candidates in (
        ("lines", "uncovered_changed_lines_shown", coverage_feedback(draft)),
        ("branches", "uncovered_changed_branches_shown", branch_feedback(draft)),
    ):
        targets = candidates or []
        before = [r for r in draft["observations"] if r["revision"] == "head"]
        after = [r for r in final["observations"] if r["revision"] == "head"]
        metric = "changed_" + kind
        if any("test_body_" + metric in r or "test_body_coverage_measured" in r for r in before):
            metric = "test_body_" + metric
        original = _scope_points(before, metric)
        measured = _scope_points(after, metric)
        row = {"targets": targets, "scope": metric, "shown": protocol.get(field, []), "reached": None}
        if not draft["behavioral_candidate"]:
            row["status"] = "draft_ineligible"
        elif original is None:
            row["status"] = "draft_scope_unavailable"
        elif not targets:
            row["status"] = "no_draft_targets"
        elif measured is None or measured[0] != original[0]:
            row["status"] = "final_scope_unavailable_or_changed"
        else:
            row["status"] = "measured"
            row["reached"] = [t for t in targets if (t["file"], (t["from"], t["to"]) if kind == "branches"
                                                       else t["line"]) in measured[1]]
        result[kind] = row
    return result
