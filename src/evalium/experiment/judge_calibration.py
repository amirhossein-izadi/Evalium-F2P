"""Measure blinded votes against independent executions, never use them for selection."""

import json
from collections import Counter, defaultdict

from ..artifacts import sha
from ..discrimination.calibration import audit_panel_votes
from ..research.review.ballots import read_ballot
from ..research.review.packets import validated_packet
from .panel_batch import load_assignment
from .panel_report import build_report


def _fraction(numerator, denominator):
    return {"count": numerator, "total": denominator, "rate": numerator / denominator if denominator else None}


def score_forecasts(rows):
    """Fixed threshold, conditional on observed variants. Never impute absent forecasts."""
    cases = [(r["probability"], int(bool(r["survivors"]))) for r in rows if r.get("probability") is not None]
    if any(type(p) not in (int, float) or not 0 <= p <= 1 for p, _ in cases):
        raise ValueError("Invalid survival probability")
    signals = sum(p >= 0.5 for p, _ in cases)
    hits = sum(p >= 0.5 and label for p, label in cases)
    positives = sum(label for _, label in cases)
    return {
        "available": _fraction(len(cases), len(rows)), "threshold": 0.5,
        "true_positives": hits, "false_positives": signals - hits,
        "false_negatives": positives - hits, "true_negatives": len(cases) - positives - signals + hits,
        "recall": _fraction(hits, positives), "precision": _fraction(hits, signals),
        "brier": sum((p - y) ** 2 for p, y in cases) / len(cases) if cases else None,
        "constant_half_brier": 0.25 if cases else None,
    }


def summarize(rows):
    """One vote per PR and distinct source. Cluster consistency within PR only."""
    other = [r for r in rows if not r["self_review"]]
    measured = [r for r in other if r["vector"]]
    decisive = [r for r in measured if r["decision"] in {"accepted", "rejected"}]
    accepted = [r for r in decisive if r["decision"] == "accepted"]
    weak = [r for r in decisive if r["survivors"] or r["false_rejections"]]
    groups = defaultdict(list)
    for row in decisive:
        groups[row["instance"], tuple(sorted(row["vector"].items()))].append(row["decision"])
    repeated = [v for v in groups.values() if len(v) > 1]
    return {
        "distinct_tests": len(rows),
        "excluded_self_reviews": len(rows) - len(other),
        "other_model_prs": len({r["instance"] for r in other}),
        "survival_forecast": score_forecasts(measured),
        "measurable": _fraction(len(measured), len(other)),
        "decisive": _fraction(len(decisive), len(measured)),
        "measured_decisions": dict(Counter(r["decision"] for r in measured)),
        "survivor_among_accepted": _fraction(sum(bool(r["survivors"]) for r in accepted), len(accepted)),
        "control_rejection_among_accepted": _fraction(sum(bool(r["false_rejections"]) for r in accepted), len(accepted)),
        "rejected_among_measured_weak": _fraction(sum(r["decision"] == "rejected" for r in weak), len(weak)),
        "discordant_same_vector_groups": _fraction(sum(len(set(v)) > 1 for v in repeated), len(repeated)),
    }


def _reviewer(root, assessment, records, entries, directory, packet, key):
    ballot = directory / "judge-ballot.json"
    report = json.loads((directory / "judge-report.json").read_bytes())
    name, votes = read_ballot(ballot, key["packet_id"], packet["items"])
    model = report["model"]
    if (not isinstance(model, str) or not model.strip() or name != report["reviewer"]
            or report["packet_id"] != key["packet_id"] or set(report["details"]) != set(packet["items"])
            or {k for k, v in report["details"].items() if v["status"] == "rated"} != set(votes)):
        raise ValueError("Mismatched judge metadata or partial ballot")
    if report.get("ballot_sha256", sha(ballot.read_bytes())) != sha(ballot.read_bytes()):
        raise ValueError("Judge ballot digest mismatch")
    sources = defaultdict(set)
    predictions = defaultdict(set)
    by_report = {e["report_sha256"]: e for e in entries}
    for code, owners in key["owners"].items():
        for owner in owners:
            if owner["origin"] == "generated":
                entry = by_report[owner["report_sha256"]]
                source = entry["instance"], entry["candidate_sha256"]
                sources[source].add(entry["model"])
                forecast = report["details"][code].get("forecast")
                predictions[source].add(forecast["probability"] if forecast else None)
    rows = []
    for pr, record in records.items():
        by_source, roles = {}, {}
        if "ratings" in record:
            path = assessment / "panels" / pr / "automatic.json"
            audit = audit_panel_votes(root, ballot, path)
            by_source = {p["candidate_sha256"]: p for p in audit["profiles"]}
            roles = {v["id"]: v["role"] for v in json.loads(path.read_bytes())["variants"]}
        for (instance, digest), writers in sources.items():
            if instance != pr:
                continue
            profile = by_source.get(digest, {})
            vector = profile.get("measured_outcomes") or {}
            values = predictions[pr, digest]
            probability = next(iter(values)) if len(values) == 1 else None
            rows.append({"instance": pr, "probability": probability, "candidate_sha256": digest, "self_review": model in writers,
                         "decision": profile.get("decision"), "vector": vector,
                         "panel_status": record["status"],
                         "survivors": sorted(k for k, v in vector.items() if roles[k] == "partial_fix" and v == "accepted"),
                         "false_rejections": sorted(k for k, v in vector.items() if roles[k] == "accepted_control"
                                                    and v == "rejected")})
    return {"reviewer": name, "model": model, "protocol": report["evidence_protocol"],
            "report_sha256": sha((directory / "judge-report.json").read_bytes()),
            "ballot_sha256": sha(ballot.read_bytes()), "digest_recorded": "ballot_sha256" in report,
            "summary": summarize(rows), "observations": rows}


def calibrate_judges(root, assessment, directories, *, panel_report=None):
    packet, key = validated_packet(root)
    _, entries, _ = load_assignment(root)
    study = build_report(root, assessment) if panel_report is None else panel_report
    reviews = [_reviewer(root, assessment, study["instances"], entries, path, packet, key) for path in directories]
    if not reviews or any(len({r[k] for r in reviews}) != len(reviews) for k in ("model", "reviewer")):
        raise ValueError("Require distinct reviewers and distinct models")
    return {"packet_id": key["packet_id"], "assessment_sha256": study["assessment_sha256"],
            "assigned_prs": study["assigned"], "panel_statuses": study["status_counts"],
            "scope": "Conditional on calibrated variants. Panel sensitivity and semantic relevance are distinct.",
            "reviews": reviews}
