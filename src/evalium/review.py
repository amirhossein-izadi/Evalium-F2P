"""Issue-grounded review of frozen tests, with method labels kept in a separate key."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from statistics import mean

from .assertion_profile import assertion_profile
from .developer_selectors import django_source_selector
from .native_runner.selectors import function_selector, resolve_function_selectors
from .artifacts import write_json
from .review_calibration import calibrate, export_promptfoo_tests
from .study import read_frozen


RUBRIC = {
    "relation": ["direct", "adjacent", "unrelated", "uncertain"],
    "expectation_basis": ["issue", "documented_api", "preexisting_behavior", "implementation_only", "unknown"],
    "failure_cause": ["intended_behavior", "other_behavior", "environment", "uncertain"],
}


def test_excerpt(root, selector, changed_files=None):
    """Extract the selected developer function or method, including decorators."""
    if "::" not in selector:
        if function_selector(selector):
            try:
                selector = resolve_function_selectors(root, [selector], changed_files)[selector]
            except (ValueError, SyntaxError, OSError):
                return None
        else:
            selector = django_source_selector(root, selector)
        if selector is None:
            return None
    file, *names = selector.split("[", 1)[0].split("::")
    path = (root / file).resolve()
    if not names or not path.is_relative_to(root.resolve()) or not path.is_file():
        return None
    try:
        return method_excerpt(path.read_text(), names)
    except UnicodeError:
        return None


def method_excerpt(source, names):
    if not names:
        return None
    lines = source.splitlines()
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return None
    for name in names:
        matches = [node for node in body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == name]
        if len(matches) != 1:
            return None
        node, = matches
        body = node.body
    if isinstance(node, ast.ClassDef):
        return None
    first = min([node.lineno] + [item.lineno for item in node.decorator_list])
    return "\n".join(lines[first - 1:node.end_lineno])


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
