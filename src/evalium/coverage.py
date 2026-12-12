"""Comparable coverage across independent replays."""

import hashlib
import json


def denominator_digest(files):
    """Hash coordinates, including file identity, independently of observed hits."""
    points = {name: sorted(row["eligible"]) for name, row in files.items()}
    return hashlib.sha256(json.dumps(points, sort_keys=True).encode()).hexdigest()



def stable_coverage(observations, metric="changed_lines", *, status="passed"):
    """Intersect observed hits on a fixed denominator for the requested scope."""
    if metric not in {"changed_lines", "changed_branches", "test_body_changed_lines", "test_body_changed_branches"}:
        raise ValueError(f"Unknown patch coverage metric {metric!r}")
    if not observations or any(
        ob["status"] != status or not ob.get("coverage_measured", True) or metric not in ob
        or (metric.startswith("test_body_") and not ob.get("test_body_coverage_measured", True))
        for ob in observations
    ):
        return None
    initial = observations[0]
    first = initial[metric]
    if any(set(ob[metric]) != set(first) or ob.get("test") != initial.get("test")
           or set(ob.get("calls", {})) != set(initial.get("calls", {})) for ob in observations[1:]):
        return None
    branches = metric.endswith("_branches")

    def as_set(values):
        return {tuple(value) for value in values} if branches else set(values)

    def as_list(values):
        return [list(arc) for arc in sorted(values)] if branches else sorted(values)

    result = {}
    for path, counts in first.items():
        eligible = as_set(counts["eligible"])
        hits = eligible.copy()
        for ob in observations:
            row = ob[metric][path]
            replay_hits = as_set(row["hit"])
            if as_set(row["eligible"]) != eligible or not replay_hits <= eligible:
                return None
            hits.intersection_update(replay_hits)
        result[path] = {"eligible": as_list(eligible), "hit": as_list(hits)}
    return result
