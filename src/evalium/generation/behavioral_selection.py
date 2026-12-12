"""Select after generation. Only the public diff supplies training edits."""

from pathlib import Path

from ..case import sha
from ..sandbox import reference_verdict
from .edit_identity import tree_id
from .hardening import Hardening, promotion, verify_measurement
from .selection import head_coverage, select_candidate
from .training_edits import MAX_EDITS, training_rivals

POLICY = "behavioral_selection"
VERSION = "behavioral-selection-v2"


def _comparable(previous, revision):
    def uses_body(attempt):
        return any("test_body_coverage_measured" in ob or "test_body_changed_lines" in ob
                   for ob in attempt["observations"] if ob["revision"] == "head")

    if uses_body(previous) != uses_body(revision):
        return False
    for branches in (False, True):
        left = head_coverage(previous, branches=branches)
        right = head_coverage(revision, branches=branches)
        if left is None or right is None or left[0] != right[0] or not left[1] <= right[1]:
            return False
    return True


def _eligible(attempts):
    unique = {}
    for row in attempts:
        if row["behavioral_candidate"]:
            unique.setdefault(row["sha256"], row)
    return list(unique.values())


def _decide(previous, revision, evidence):
    if not _comparable(previous, revision):
        return {"promoted": False, "reason": "coverage_loss_or_unmeasured"}
    selected, reason = select_candidate([previous, revision])
    improved = selected is revision
    if not evidence:
        return {"promoted": improved, "reason": reason if improved else "no_training_evidence"}
    old, new = evidence[previous["sha256"]], evidence[revision["sha256"]]
    if any(row["head_joint"]["status"] in {"timeout", "runner_error"} for row in (old, new)):
        return {"promoted": False, "reason": "joint_execution_unavailable"}
    decision = promotion(old, new)
    if decision["reason"] in {"reference_ineligible", "reference_recovered", "lost_detection"}:
        return decision
    if "inconclusive" in old["outcomes"].values() or "inconclusive" in new["outcomes"].values():
        return {**decision, "promoted": False, "reason": "inconclusive_training_evidence"}
    if improved:
        return {**decision, "promoted": True, "reason": reason}
    return decision


def _choose(attempts, evidence):
    candidates = _eligible(attempts)
    if not candidates:
        return [attempts[-1]], "last_unsuccessful", []
    accepted, reason, decisions = candidates[:1], "first_behavioral_flip", []
    for trial in candidates[1:]:
        incumbent = accepted[-1]
        decision = _decide(incumbent, trial, evidence)
        decisions.append({"incumbent": incumbent["sha256"], "trial": trial["sha256"], **decision})
        if decision["promoted"]:
            accepted.append(trial)
            reason = decision["reason"]
    return accepted, reason, decisions


def _challengers(attempts):
    rows = _eligible(attempts)
    return rows if any(_comparable(rows[0], row) for row in rows[1:]) else []


def select_with_evidence(sandbox, directory, attempts):
    rows = _challengers(attempts)
    exclusions = []
    rivals = training_rivals(sandbox, exclusions=exclusions) if rows else {}
    evaluator = Hardening(sandbox, directory, rivals=rivals)
    measurements = {a["sha256"]: evaluator.measure(a) for a in rows} if rivals else {}
    accepted, reason, decisions = _choose(attempts, measurements)
    ledger = {
        "protocol": VERSION, "excluded_binding_risks": exclusions,
        "offered_edits": [{**r.describe(), "tree_id": tree_id(r.path, r.content)} for r in rivals.values()],
        "controls": evaluator.controls, "measurements": measurements, "decisions": decisions,
        "approved": [a["sha256"] for a in accepted],
    }
    return accepted, reason, ledger


def replay_selection(directory, attempts, ledger, instance):
    """Reconstruct the approved chain from raw measurements, including lost detections."""
    for candidate in attempts:
        path = directory / candidate["artifact"]
        observations = candidate["observations"]
        if (path.parent != directory or path.is_symlink() or sha(path.read_bytes()) != candidate["sha256"]
                or [ob["revision"] for ob in observations] != ["base", "head"] * 2
                or reference_verdict(observations, instance)["behavioral_candidate"] is not candidate["behavioral_candidate"]):
            raise ValueError("Training screen or candidate mismatch")
    edits, controls, evidence = ledger["offered_edits"], ledger["controls"], ledger["measurements"]
    ids = {r["id"] for r in edits}
    rows = _challengers(attempts)
    if (ledger["protocol"] not in {"behavioral-selection-v1", VERSION} or len(ids) != len(edits) or len(ids) > MAX_EDITS
            or (edits and not rows) or any(Path(e["path"]).is_absolute() or ".." in Path(e["path"]).parts
                                         or not e["tree_id"].startswith("ast:") for e in edits)):
        raise ValueError("Invalid training edit inventory")
    if set(evidence) != ({r["sha256"] for r in rows} if edits else set()):
        raise ValueError("Incomplete training measurements")
    if (set(controls) != (ids if any(r["reference_eligible"] for r in evidence.values()) else set())
            or any(c["revision"] != "head" for c in controls.values())):
        raise ValueError("Incomplete training controls")
    if edits:
        for row in rows:
            verify_measurement(evidence[row["sha256"]], row, controls)
    accepted, reason, decisions = _choose(attempts, evidence)
    if ledger["approved"] != [r["sha256"] for r in accepted] or ledger["decisions"] != decisions:
        raise ValueError("Inconsistent behavioral selection decisions")
    return accepted, reason
