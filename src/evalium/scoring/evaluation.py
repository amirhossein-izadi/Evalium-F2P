"""Score a candidate from any generator using fresh base/head observations."""
from .coverage import stable_coverage
from ..failure_paths import exception_identity
from .oracles import audit_assertion
from ..execution.sandbox import classify_base_failure, reference_verdict

FINAL_REPEATS = 3


def reproduction_evidence(score):
    observations = score.get("observations") or []
    revisions = [ob["revision"] for ob in observations]
    complete = set(revisions) == {"base", "head"}
    reverse = None
    if complete and revisions.count("base") == revisions.count("head") >= 2:
        swapped = [{**ob, "revision": "base" if ob["revision"] == "head" else "head"} for ob in observations]
        reverse = reference_verdict(swapped, None)["behavioral_candidate"]
    return {
        "base_failure_kind": score.get("failure_kind"),
        "reverse_behavioral_flip": reverse,
        "observed_executable": (
            all(ob["status"] == "passed" or classify_base_failure(ob, None) in {
                "assertion_in_test", "product_exception",
            } for ob in observations)
            if complete
            else None
        ),
    }


def screening_verdict(score):
    """Classify the observed flip before checking the pre-existing suite."""
    observations = score["observations"]
    statuses = {r["status"] for r in observations}
    if statuses & {"timeout", "runner_error"}:
        return "infrastructure_failure"
    if statuses & {"load_error", "invalid_test_count", "nonstandard_outcome"}:
        return "invalid_candidate"
    for side in ("base", "head"):
        signatures = {(r["status"], r.get("test"), exception_identity(r))
                      for r in observations if r["revision"] == side}
        if len(signatures) != 1:
            return "inconsistent_replays"
    if any(r["status"] != "passed" for r in observations if r["revision"] == "head"):
        return "fails_on_fixed_revision"
    if all(r["status"] == "passed" for r in observations if r["revision"] == "base"):
        return "passes_on_both"
    if not score["stable_flip"]:
        return "inconsistent_replays"
    if not score["behavioral_candidate"]:
        return "unattributed_failure"
    return "behavioral_candidate_pending_review"


def preview_verdict(score):
    screening = screening_verdict(score)
    if screening == "behavioral_candidate_pending_review":
        return "observed_flip_requires_replays"
    return screening


def verdict(score):
    screening = screening_verdict(score)
    if screening == "behavioral_candidate_pending_review" and not score["p2p"]["passed"]:
        return "preexisting_panel_failed"
    return screening


def panel_passed(baseline, joint):
    return (all(r["status"] == "passed" for r in baseline)
            and joint["status"] == "passed" and joint.get("panel", {}).get("status") == "passed")


def final_score(sandbox, candidate, *, audit=False):
    score = sandbox.verify(candidate, repeats=FINAL_REPEATS)
    panel = [sandbox.observe(revision, b"", "panel") for revision in ("base", "head")]
    joint = sandbox.observe("head", candidate, "combined")
    score["p2p"] = {
        "baseline": panel, "with_candidate": joint,
        "passed": panel_passed(panel, joint),
    }
    changed = stable_coverage([r for r in score["observations"] if r["revision"] == "head"])
    score["coverage_comparable"] = changed is not None
    old = panel[1].get("changed_lines", {})
    score["changed_coverage"] = {
        path: {
            **counts,
            "marginal_hit": (sorted(set(counts["hit"]) - set(old[path]["hit"]))
                             if path in old and set(counts["eligible"]) == set(old[path]["eligible"])
                             and panel[1]["status"] == "passed"
                             and panel[1].get("coverage_measured", True) else None),
        }
        for path, counts in (changed or {}).items()
    }
    heads = [r for r in score["observations"] if r["revision"] == "head"]
    score["coverage_scopes"] = {metric: stable_coverage(heads, metric) for metric in (
        "changed_branches", "test_body_changed_lines", "test_body_changed_branches")}
    score["verdict"] = verdict(score)
    if audit:
        score["assertion_audit"] = audit_assertion(sandbox, candidate, score)
    return score


def checked_reference(observations, panel, instance):
    baseline, joint = panel["baseline"], panel["with_candidate"]
    if ([row["revision"] for row in observations] != ["base", "head"] * FINAL_REPEATS
            or [row["revision"] for row in baseline] != ["base", "head"] or joint["revision"] != "head"):
        raise ValueError("incomplete fallback trial observations")
    if panel["passed"] is not panel_passed(baseline, joint):
        raise ValueError("fallback trial P2P disagrees with observations")
    return {**reference_verdict(observations, instance), "p2p": panel}
