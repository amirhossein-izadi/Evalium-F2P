"""Shared rubric and validation of reviewer ballots."""
import json


RUBRIC = {
    "relation": ["direct", "adjacent", "unrelated", "uncertain"],
    "expectation_basis": ["issue", "documented_api", "preexisting_behavior", "implementation_only", "unknown"],
    "failure_cause": ["intended_behavior", "other_behavior", "environment", "uncertain"],
}


def read_ballot(path, packet_id, items):
    data = json.loads(path.read_text())
    if data["packet_id"] != packet_id or not isinstance(data["reviewer"], str) or not data["reviewer"].strip():
        raise ValueError("Review must identify the matching packet and a reviewer")
    votes = {}
    for code, rating in data["ratings"].items():
        if code not in items:
            raise ValueError(f"Unknown review item {code}")
        if "unrated" in rating:
            if (rating["unrated"] not in {"unreviewable_source", "invalid_checklist", "invalid_response"}
                    or rating.get("relation") != "uncertain" or rating.get("expectation_basis") != "unknown"
                    or rating.get("failure_cause") != "uncertain"):
                raise ValueError(f"Inconsistent unrated review for {code}")
            continue
        if all(rating.get(k) is None for k in RUBRIC) and not rating.get("rationale") and not rating.get("behaviors"):
            continue
        if any(rating.get(k) not in choices for k, choices in RUBRIC.items()):
            raise ValueError(f"Incomplete or invalid rating for {code}")
        if (not isinstance(rating.get("rationale"), str) or not rating["rationale"].strip() or
                not isinstance(rating["behaviors"], list) or
                not all(isinstance(s, str) and s.strip() for s in rating["behaviors"])):
            raise ValueError(f"Missing evidence or invalid behavior labels for {code}")
        accepted = (rating["relation"] == "direct" and rating["expectation_basis"] in
                    {"issue", "documented_api", "preexisting_behavior"} and rating["failure_cause"] == "intended_behavior")
        uncertain = ("uncertain" in (rating["relation"], rating["failure_cause"]) or rating["expectation_basis"] == "unknown")
        decision = "accepted" if accepted else "uncertain" if uncertain else "rejected"
        if accepted and not rating["behaviors"]:
            raise ValueError(f"Accepted item requires at least one observable behavior for {code}")
        votes[code] = {"decision": decision, **{k: rating[k] for k in (*RUBRIC, "behaviors", "rationale")}}
    return data["reviewer"].strip(), votes
