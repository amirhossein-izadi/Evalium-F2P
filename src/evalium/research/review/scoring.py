"""Aggregate votes and measure agreement over the assigned cohort."""
from collections import Counter, defaultdict
import json
from statistics import mean

from .ballots import read_ballot
from .review_calibration import calibrate, export_promptfoo_tests


def score_packet(experiment, packet, key, ballots, *, promptfoo_tests, aggregation):
    voters = {}
    for path in ballots:
        name, votes = read_ballot(path, key["packet_id"], packet["items"])
        if name in voters:
            raise ValueError("Each reviewer must have a distinct identifier")
        voters[name] = votes
    outcomes, generated = {}, {}
    labels = defaultdict(set)
    unknown = set()
    for code, owners in key["owners"].items():
        votes = {name: ballot[code] for name, ballot in voters.items() if code in ballot}
        decisions = {v["decision"] for v in votes.values()}
        majority = next((label for label in ("accepted", "rejected")
                         if sum(v["decision"] == label for v in votes.values()) * 2 > len(voters)), None)
        if aggregation == "majority" and majority is not None:
            decision = majority
        elif len(decisions) > 1:
            decision = "disputed"
        elif len(votes) < len(voters) or not votes:
            decision = "pending"
        else:
            decision = decisions.pop()
        outcomes[code] = {"decision": decision, "ratings": votes}
        for owner in owners:
            group = (owner["instance"], owner.get("model"), owner.get("arm"))
            if owner["origin"] == "generated":
                generated[group] = decision
            if decision == "accepted":
                # Only behavior labels on which the submitted reviewers agree.
                sets = [set(v["behaviors"]) for v in votes.values() if v["decision"] == "accepted"]
                labels[group].update(set.intersection(*sets))
                if len(sets) != len(voters) or any(s != sets[0] for s in sets):
                    unknown.add(group)
            elif decision != "rejected":
                unknown.add(group)
    path = experiment / "results.json"
    if path.exists() or path.is_symlink():
        run = json.loads(path.read_bytes())
        summaries, overlaps = _run_metrics(run, key, generated, labels, unknown)
        scope = "experiment"
    else:
        # Ballots and distinct-item calibration remain measurable without a
        # cohort denominator. Never infer the missing assignments from winners.
        summaries, overlaps = None, None
        scope = "packet_only"
    calibration, references = calibrate(outcomes, key["owners"], voters)
    if promptfoo_tests is not None:
        export_promptfoo_tests(promptfoo_tests, packet, references)
    return {"packet_id": key["packet_id"], "aggregation": aggregation, "reviewers": list(voters), "items": outcomes,
            "scope": scope, "generated_screen_calibration": calibration,
            "summaries": summaries, "behavior_overlap_for_reviewed_offline_subset": overlaps}


def _run_metrics(run, key, generated, labels, unknown):
    assigned = set()
    summaries, overlaps = [], []
    human_scored = {o["instance"] for group in key["owners"].values() for o in group if o["origin"] == "developer"}
    missing_excerpts = {i for i, _ in key["unavailable_developer_excerpts"]}
    for summary in run["models"].values():
        model = summary["cohort"]["model"]
        for arm in summary["cohort"]["arms"]:
            counts = Counter()
            credit = []
            for row in summary["instances"]:
                instance = row["instance"]
                group = (instance, model, arm)
                evidence = row["arms"][arm]
                if group in assigned or evidence["candidate_passed"] is not (group in generated):
                    raise ValueError("Inconsistent review assignment in results.json")
                assigned.add(group)
                decision = generated.get(group)
                if decision is None:
                    if evidence["status"] in {"evaluated", "no_shared_draft"}:
                        decision = "no_valid_candidate"
                    else:
                        decision = "unobserved"
                counts[decision] += 1
                marginal = evidence.get("marginal_fraction")
                if decision in {"accepted", "rejected", "no_valid_candidate"} and marginal is not None:
                    credit.append(marginal if decision == "accepted" else 0.0)
                human = (instance, None, None)
                if (instance in human_scored and instance not in missing_excerpts and human not in unknown
                        and group not in unknown and decision in {"accepted", "rejected", "no_valid_candidate"}):
                    a, b = labels[group], labels[human]
                    overlaps.append({"instance": instance, "model": model, "arm": arm, "shared": sorted(a & b),
                                     "generated_only": sorted(a - b), "developer_only": sorted(b - a)})
            summaries.append({"model": model, "arm": arm, "assigned": len(summary["instances"]),
                              "counts": dict(counts), "confirmed_meaningful": counts["accepted"],
                              "audited_marginal_coverage_mean": mean(credit) if credit else None,
                              "audited_marginal_coverage_count": len(credit)})
    if not generated.keys() <= assigned:
        raise ValueError("Missing frozen review assignment in results.json")
    return summaries, overlaps
