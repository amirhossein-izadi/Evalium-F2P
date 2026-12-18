"""Issue-grounded review of frozen tests, with method labels kept in a separate key."""
from collections import defaultdict
from hashlib import sha256
import json

from ...scoring.assertion_profile import assertion_profile
from ...artifacts import write_json
from ..freeze import read_frozen
from .ballots import RUBRIC, read_ballot
from .excerpts import method_excerpt, test_excerpt
from .scoring import _run_metrics, score_packet


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _failure_message(value):
    return next((line.strip()[-900:] for line in reversed(value.splitlines()) if line.strip()), "")


def _developer_evidence(comparisons):
    """Retain only the selector, excerpt and observed failure that define a review item."""
    evidence = []
    for comparison in comparisons:
        sources = comparison.get("review_sources", {})
        for selector in comparison.get("developer_relevant_tests", []):
            source = sources.get(selector)
            failure = None
            if source:
                first = comparison["developer"]["base"][0]
                call = first.get("call_failures", {}).get(selector, {})
                message = call.get("message") or first.get("failure_details", {}).get(selector, "")
                failure = {"exception": call.get("exception"), "message": _failure_message(message)}
            evidence.append({"instance": comparison["instance"], "selector": selector,
                             "source": source, "failure": failure})
    return evidence


def _review_items(frozen, entries, developer):
    """Derive each blind identifier and all its owners from the same source evidence."""
    items, owners, unavailable = {}, defaultdict(list), []
    instances = {entry["instance"] for entry in entries}

    def add(instance, source, failure, owner):
        item = {"instance": instance, "source": source, "base_failure": failure}
        code = fingerprint(item)[:24]
        if code in items and items[code] != item:
            raise ValueError("Review identifier collision")
        items[code] = item
        owners[code].append(owner)

    for entry in entries:
        stored = json.loads((frozen / entry["report"]).read_bytes())
        score = stored["score"]
        if not (score["behavioral_candidate"] and score["p2p"]["passed"]):
            continue
        observations = [ob for ob in score["observations"] if ob["revision"] == "base"]
        ob = observations[0]
        failure = {"exception": ob.get("exception"), "message": _failure_message(ob.get("detail", ""))}
        source = (frozen / entry["candidate"]).read_text()
        names = ob.get("test", "").removeprefix("test_candidate.").split(".")
        excerpt = method_excerpt(source, names)
        add(entry["instance"], excerpt or source, failure,
            {"origin": "generated", "instance": entry["instance"], "model": entry["model"],
             "arm": entry.get("arm", "guided" if entry["guided"] else "baseline"),
             "report_sha256": entry["report_sha256"]})
    for row in developer:
        instance, selector = row["instance"], row["selector"]
        if instance not in instances:
            raise ValueError("Developer review evidence outside the frozen cohort")
        if not row["source"]:
            unavailable.append([instance, selector])
            continue
        add(instance, row["source"], row["failure"],
            {"origin": "developer", "instance": instance, "selector": selector})
    return items, owners, unavailable


def _comparison_path(frozen):
    # Isolated judge directories link to the original experiment's frozen directory.
    return frozen.resolve().parent / "developer" / "comparison.json"


def prepare_packet(frozen, public, comparisons, target):
    entries = read_frozen(frozen)
    developer = _developer_evidence(comparisons)
    items, owners, unavailable = _review_items(frozen, entries, developer)
    target.mkdir(parents=True, exist_ok=False)
    reviewed_instances = {item["instance"] for item in items.values()}
    problems = {r["instance_id"]: {"issue": r["problem_statement"], "production_diff": r["patch"]}
                for r in public if r["instance_id"] in reviewed_instances}
    if set(problems) != reviewed_instances:
        raise ValueError("Missing public PR context for review")
    packet = {"version": 1, "rubric": RUBRIC, "instructions": (
        "Review the public issue and diff, test source and observed base failure. Record the observable "
        "requirement and the evidence for the expected outcome. Use the same short behavior labels for "
        "equivalent behaviors within a PR. Choose uncertain when the supplied evidence is insufficient."),
        "problems": problems, "items": dict(sorted(items.items()))}
    packet_id = fingerprint(packet)
    write_json(target / "packet.json", packet)
    write_json(target / "assertion-profiles.json", {
        "packet_id": packet_id, "scope": "Syntactic assertion sites in each eligible review excerpt",
        "items": {code: assertion_profile(item["source"]) for code, item in packet["items"].items()},
        "unavailable_developer_excerpts": len(unavailable),
    })
    write_json(target / "ratings-template.json", {"packet_id": packet_id, "reviewer": "",
        "ratings": {code: {"relation": None, "expectation_basis": None, "failure_cause": None,
                           "behaviors": [], "rationale": ""} for code in sorted(items)}})
    if developer and not _comparison_path(frozen).exists():
        # Direct callers can supply comparisons in memory. Keep the replay input
        # outside both the blinded packet and the mutable owner mapping.
        write_json(target / "operator-evidence.json", developer)
    write_json(target / "operator-key.json", {"packet_id": packet_id, "owners": owners,
               "unavailable_developer_excerpts": unavailable,
               "developer_evidence_sha256": fingerprint(developer),
               "freeze_digest": fingerprint(entries)})
    return {"items": len(items), "unavailable_developer_excerpts": len(unavailable), "packet_id": packet_id}


def validated_packet(experiment):
    review = experiment / "review"
    packet = json.loads((review / "packet.json").read_text())
    key = json.loads((review / "operator-key.json").read_text())
    frozen = read_frozen(experiment / "frozen")
    if fingerprint(packet) != key["packet_id"] or fingerprint(frozen) != key["freeze_digest"]:
        raise ValueError("Review packet or frozen cohort changed")
    comparison = _comparison_path(experiment / "frozen")
    if comparison.exists():
        developer = _developer_evidence(json.loads(comparison.read_bytes()))
    elif (review / "operator-evidence.json").exists():
        developer = json.loads((review / "operator-evidence.json").read_bytes())
    else:
        developer = []
    # Older review keys lack this digest. Rebuild *all* items and bindings
    # anyway. A developer label without its source comparison is unverifiable.
    if "developer_evidence_sha256" in key and fingerprint(developer) != key["developer_evidence_sha256"]:
        raise ValueError("Missing or changed developer evidence for review attribution")
    items, owners, unavailable = _review_items(experiment / "frozen", frozen, developer)
    if (packet["items"] != items or key["owners"] != owners
            or key["unavailable_developer_excerpts"] != unavailable):
        raise ValueError("Review attribution disagrees with frozen or developer evidence")
    if set(packet["problems"]) != {item["instance"] for item in items.values()}:
        raise ValueError("Review context does not match the verified items")
    return packet, key


def score_reviews(experiment, ballots, *, promptfoo_tests=None, aggregation="unanimous"):
    if aggregation not in {"unanimous", "majority"}:
        raise ValueError("Unknown semantic aggregation")
    packet, key = validated_packet(experiment)
    return score_packet(experiment, packet, key, ballots, promptfoo_tests=promptfoo_tests, aggregation=aggregation)
