"""Calibrate semantic judgements on unique, automatically passing generated evidence."""
from collections import Counter
from itertools import combinations
import json


def reviewer_agreement(cases, left, right):
    pairs = [(votes[left]["decision"], votes[right]["decision"]) for votes in cases
             if left in votes and right in votes]
    n = len(pairs)
    left_counts = Counter(a for a, _ in pairs)
    right_counts = Counter(b for _, b in pairs)
    matches = sum(a == b for a, b in pairs)
    chance_numerator = sum(count * right_counts[label] for label, count in left_counts.items())
    denominator = n * n - chance_numerator
    return {"reviewers": [left, right], "co_rated": n, "agreements": matches,
            "agreement_fraction": matches / n if n else None,
            "cohens_kappa": (n * matches - chance_numerator) / denominator if denominator else None,
            "left_labels": dict(left_counts), "right_labels": dict(right_counts)}


def calibrate(outcomes, owners, reviewers):
    cases = {code: result for code, result in outcomes.items()
             if any(owner["origin"] == "generated" for owner in owners[code])}
    references = {}
    counts = Counter()
    for code, result in cases.items():
        decision = result["decision"]
        if (decision in {"accepted", "rejected"} and len(result["ratings"]) == len(reviewers) >= 2
                and all(vote["decision"] == decision for vote in result["ratings"].values())):
            references[code] = decision
            counts[decision] += 1
        else:
            counts["unresolved"] += 1
    total = len(cases)
    accepted = counts["accepted"]
    resolved = len(references)
    ratings = [result["ratings"] for result in cases.values()]
    audit = {
        "unit": "distinct generated evidence item passing the automatic F2P and P2P screen",
        "screen_positives": total, "consensus_accepted": accepted,
        "consensus_rejected": counts["rejected"], "unresolved": counts["unresolved"],
        "acceptance_among_resolved": accepted / resolved if resolved else None,
        "acceptance_bounds_over_screen_positives": [accepted / total, (accepted + counts["unresolved"]) / total]
        if total else None,
        "agreement_before_consensus": [reviewer_agreement(ratings, left, right)
                                       for left, right in combinations(sorted(reviewers), 2)],
    }
    return audit, references


def export_promptfoo_tests(path, packet, references):
    if not references:
        raise ValueError("No generated items with two or more unanimous, decisive reviews to export")
    tests = []
    for code, label in sorted(references.items()):
        item = packet["items"][code]
        evidence = {**packet["problems"][item["instance"]], "source": item["source"],
                    "base_failure": item["base_failure"]}
        tests.append({"description": code, "vars": {"evidence": json.dumps(evidence, ensure_ascii=False)},
                      "assert": [{"type": "equals", "value": label}]})
    payload = json.dumps(tests, indent=2, ensure_ascii=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
