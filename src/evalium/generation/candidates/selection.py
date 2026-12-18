"""Coverage feedback and shared candidate selection policy for every arm."""
from ...scoring.coverage import stable_coverage


def _metric(heads, kind):
    metric = "changed_" + kind
    scoped = "test_body_" + metric
    if any(scoped in r or "test_body_coverage_measured" in r for r in heads):
        return scoped
    return metric


def head_coverage(attempt, *, branches=False):
    """Use execution during the test body when the worker supplies that scope."""
    heads = [r for r in attempt["observations"] if r["revision"] == "head"]
    return _scope_points(heads, _metric(heads, "branches" if branches else "lines"))


def _scope_points(heads, metric):
    branches = metric.endswith("_branches")
    stable = stable_coverage(heads, metric)
    if stable is None:
        return None
    def points(field):
        return {(path, tuple(n) if branches else n) for path, counts in stable.items() for n in counts[field]}
    return points("eligible"), points("hit")


def coverage_targets(draft, preflight_head=None):
    """Prefer gaps shared with the selected pre-PR control, within a common coverage scope."""
    heads = [ob for ob in draft["observations"] if ob["revision"] == "head"]
    result = {}
    for kind, limit in (("lines", 3), ("branches", 2)):
        metric = _metric(heads, kind)
        points = _scope_points(heads, metric) if draft["behavioral_candidate"] else None
        row = {"scope": metric, "basis": "draft_unavailable", "targets": [], "also_missed_by_control": None}
        result[kind] = row
        if points is None:
            continue
        eligible, hit = points
        gaps = sorted(eligible - hit)
        row["basis"] = "draft_only"
        panel = None
        if preflight_head and preflight_head.get("revision") == "head":
            panel = _scope_points([preflight_head], metric)
        common = None
        if panel is not None and panel[0] == eligible:
            row["basis"] = "draft_and_preexisting_control"
            common = eligible - hit - panel[1]
            # Stable ordering within each priority group makes paired targets reproducible.
            gaps.sort(key=lambda point: point not in common)

        def target(point):
            path, value = point
            if kind == "branches":
                return {"file": path, "from": value[0], "to": value[1]}
            return {"file": path, "line": value}

        row["targets"] = [target(point) for point in gaps[:limit]]
        if common is not None:
            row["also_missed_by_control"] = [target(point) for point in gaps[:limit] if point in common]
    return result


def branch_feedback(attempt):
    return coverage_targets(attempt)["branches"]["targets"]


def coverage_feedback(attempt):
    row = coverage_targets(attempt)["lines"]
    return None if row["basis"] == "draft_unavailable" else row["targets"]


def coverage_change(previous, revision, *, require_branches=False):
    """Return the first strict gain, a tie, or None for loss/incomparable evidence."""
    before, after = ([ob for ob in row["observations"] if ob["revision"] == "head"]
                     for row in (previous, revision))
    change = "equal"
    for kind in ("lines", "branches"):
        metric = _metric(before, kind)
        if metric != _metric(after, kind):
            return None
        left, right = _scope_points(before, metric), _scope_points(after, metric)
        if kind == "branches" and not require_branches and left is None and right is None:
            continue
        if left is None or right is None or left[0] != right[0] or not left[1] <= right[1]:
            return None
        if change == "equal" and left[1] < right[1]:
            change = kind
    return change


def select_candidate(attempts, *, prefer_revision_on_tie=False):
    accepted = [attempt for attempt in attempts if attempt["behavioral_candidate"]]
    if not accepted:
        return attempts[-1], "last_unsuccessful"
    selected = accepted[0]
    reason = "first_behavioral_flip"
    for revision in accepted[1:]:
        change = coverage_change(selected, revision)
        if change == "lines":
            selected, reason = revision, "behavioral_flip_with_additional_changed_lines"
        elif change == "branches":
            selected, reason = revision, "behavioral_flip_with_additional_changed_branches"
        elif change == "equal" and prefer_revision_on_tie:
            selected, reason = revision, "behavioral_revision_with_equal_changed_coverage"
    return selected, reason


def target_recovery(draft, final, protocol):
    """Score common draft holes on independent replays, including the blind baseline."""
    result = {}
    registered = protocol.get("common_coverage_targets") or coverage_targets(draft)
    for kind in ("lines", "branches"):
        field = "uncovered_changed_" + kind + "_shown"
        targets = registered[kind]["targets"]
        before = [r for r in draft["observations"] if r["revision"] == "head"]
        after = [r for r in final["observations"] if r["revision"] == "head"]
        metric = _metric(before, kind)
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
