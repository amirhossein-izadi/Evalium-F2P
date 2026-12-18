"""Audit blind ratings against frozen, independently calibrated executions.

Executable sensitivity and issue relevance are distinct. Diagnostics never
rewrite a ballot, override a verdict or promote an unmeasured variant.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..research.review.ballots import read_ballot
from ..research.review.packets import validated_packet
from ..research.freeze import read_frozen
from .scoring import score_panel


def _ratings(experiment, ballot):
    packet, key = validated_packet(experiment)
    reviewer, votes = read_ballot(ballot, key["packet_id"], packet["items"])
    decisions = {
        owner["report_sha256"]: votes.get(code, {}).get("decision", "pending")
        for code, owners in key["owners"].items()
        for owner in owners if owner["origin"] == "generated"
    }
    return reviewer, key["packet_id"], decisions


def _profiles(panel, frozen, decisions):
    """One result per distinct test body. Duplicated arms are not independent."""
    calibrated = {v["id"]: v["role"] for v in panel["variants"] if v["status"] == "calibrated"}
    compared = defaultdict(list)
    seen = set()
    for row in panel["candidates"]:
        digest = row["report_sha256"]
        if digest in seen or digest not in frozen:
            raise ValueError("Unexpected or duplicate frozen report")
        seen.add(digest)
        entry, report = frozen[digest]
        if (row["candidate_sha256"] != entry["candidate_sha256"]
                or row["instance"] != entry["instance"] or entry["instance"] != panel["instance"]
                or report["base_commit"] != panel["base_commit"]
                or report["patch_sha256"] != panel["production_patch_sha256"]
                or (report.get("image_id") or report["image"]) != panel["image_id"]):
            raise ValueError("Panel and frozen generation evidence disagree")
        values = {name: row["variants"].get(name, {}).get("outcome") for name in calibrated}
        measurable = (row["reference_eligible"] is True and digest in decisions
                      and set(calibrated.values()) == {"partial_fix", "accepted_control"}
                      and all(v in {"accepted", "rejected"} for v in values.values()))
        compared[entry["candidate_sha256"]].append((decisions.get(digest), values if measurable else None))
    if seen != set(frozen):
        raise ValueError("Panel does not cover the entire frozen instance")
    profiles = []
    for candidate, records in sorted(compared.items()):
        decision, vector = records[0]
        reasons = []
        if any(record != records[0] for record in records):
            reasons.append("duplicate_evidence_disagrees")
            vector = None
            decision = None
        if vector is None:
            reasons.append("insufficient_evidence")
        else:
            if decision == "accepted" and any(vector[v] == "accepted" for v in vector
                                               if calibrated[v] == "partial_fix"):
                reasons.append("accepted_with_surviving_partial")
            if decision == "accepted" and any(vector[v] == "rejected" for v in vector
                                               if calibrated[v] == "accepted_control"):
                reasons.append("accepted_but_rejects_control")
            if decision == "rejected" and all((vector[v] == "accepted") == (calibrated[v] == "accepted_control")
                                               for v in vector):
                reasons.append("rejected_despite_passing_measured_panel")
        profiles.append({"candidate_sha256": candidate, "copies": len(records), "decision": decision,
                         "measured_outcomes": vector, "review_flags": reasons})
    return profiles


def audit_panel_votes(experiment: Path, ballot: Path, panel_report: Path):
    """Re-score raw observations before joining on the sealed report and candidate hashes."""
    reviewer, packet_id, decisions = _ratings(experiment, ballot)
    panel = score_panel(json.loads(panel_report.read_bytes()))
    if panel["status"] == "reference_control_failed":
        raise ValueError("Panel reference control failed")
    root = experiment / "frozen"
    entries = [row for row in read_frozen(root) if row["instance"] == panel["instance"]]
    frozen = {e["report_sha256"]: (e, json.loads((root / e["report"]).read_bytes())) for e in entries}
    if not frozen or len(frozen) != len(entries):
        raise ValueError("Missing or duplicate frozen reports")
    profiles = _profiles(panel, frozen, decisions)
    groups = defaultdict(list)
    for profile in profiles:
        if profile["measured_outcomes"] and profile["decision"] in {"accepted", "rejected"}:
            groups[tuple(sorted(profile["measured_outcomes"].items()))].append(profile)
    repeated = [members for members in groups.values() if len(members) > 1]
    conflicts = [[p["candidate_sha256"] for p in group] for group in repeated
                 if len({p["decision"] for p in group}) > 1]
    return {"instance": panel["instance"], "panel_sha256": panel["panel_sha256"],
            "reviewer": reviewer, "packet_id": packet_id, "panel_status": panel["status"],
            "planned_variants": len(panel["variants"]),
            "calibrated_variants": sum(v["status"] == "calibrated" for v in panel["variants"]),
            "distinct_candidates": len(profiles), "profiles": profiles,
            "flag_counts": dict(Counter(flag for p in profiles for flag in p["review_flags"])),
            "same_measured_behavior_groups": len(repeated), "discordant_groups": conflicts}
