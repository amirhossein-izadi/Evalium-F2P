"""Compare frozen tests with all reference-qualified developer selectors on the same held-out faults."""
import json
from collections import Counter

from .benchmark import generation_arms
from .case import sha
from .discrimination import score_panel
from .artifacts import write_json


CATEGORIES = ("both", "generated_only", "developer_only", "neither", "unknown")


def qualified_outcome(score, variant):
    if not score or score.get("reference_eligible") is not True or score.get("accepts_controls") is not True:
        return "unknown"
    verdict = score["variants"].get(variant, {}).get("outcome")
    return verdict if verdict in {"rejected", "accepted"} else "unknown"


def compare_faults(panel, evidence, candidate, selectors):
    rows = []
    scores = evidence.get("developer_scores", {})
    reference = evidence.get("developer_reference", {})
    measured = {v["id"]: v for v in evidence.get("variants", [])}
    # A failed correct control disqualifies the whole human suite, even if a
    # different selector finds a partial fix.
    eligible = bool(selectors) and all(
        scores.get(s, {}).get("accepts_controls") is True and scores[s]["reference_eligible"] is True
        for s in selectors)

    def bound(variant):
        # Older artifacts may have selectors and tallies without run identity.
        binding = measured.get(variant["id"], {}).get("developer", {})
        return (bool(binding.get("image_id") and binding.get("developer_patch_sha256"))
                and binding.get("image_id") == reference.get("image_id") == evidence.get("image_id")
                and binding.get("developer_patch_sha256") == reference.get("developer_patch_sha256")
                and binding.get("instance") == panel["instance"] and binding.get("variant_sha256") == variant["sha256"])

    controls_bound = all(bound(v) for v in panel["variants"] if v["role"] == "accepted_control")
    for variant in panel["variants"]:
        if variant["role"] != "partial_fix":
            continue
        name = variant["id"]
        generated = qualified_outcome(candidate, name)
        same_run = controls_bound and bound(variant)
        developer = {s: qualified_outcome(scores.get(s), name) if same_run else "unknown" for s in selectors}
        human = "unknown"
        if eligible and same_run:
            if "rejected" in developer.values():
                human = "rejected"
            elif all(value == "accepted" for value in developer.values()):
                human = "accepted"
        pair = (generated, human)
        category = {("rejected", "rejected"): "both", ("rejected", "accepted"): "generated_only",
                    ("accepted", "rejected"): "developer_only", ("accepted", "accepted"): "neither"}.get(pair, "unknown")
        rows.append({"variant": name, "variant_sha256": variant["sha256"], "generated": generated,
                     "developer": human, "developer_by_selector": developer, "category": category})
    return rows


def write_behavior_overlap(plan, panels, root, frozen_entries):
    """Emit post-freeze comparisons with the assigned PR/arm denominator, also on partial runs."""
    arms = generation_arms(judge=plan.judge, contrast=plan.contrast != "off",
                           refinement_protocol=plan.refinement_protocol,
                           writer_interventions=getattr(plan, "writer_interventions", ()))
    def identity(row):
        arm = row.get("arm")
        if arm is None:
            arm = "guided" if row["guided"] else "baseline"
        return row["instance"], row["model"], arm

    entries = {identity(r): r for r in frozen_entries}
    if len(entries) != len(frozen_entries):
        raise ValueError("Duplicate PR, model and arm in freeze")
    output = {"scope": "F2P-qualified developer selectors listed in developer_relevant_tests",
              "instances_without_panel": [i for i in plan.instances if i not in panels], "comparisons": []}
    for instance, (path, digest) in panels.items():
        raw = path.read_bytes()
        panel = json.loads(raw)
        if sha(raw) != digest or panel["instance"] != instance:
            raise ValueError("Behavior comparison panel differs from the assigned panel")
        dest = root / "panels" / instance / "discrimination.json"
        evidence = {}
        candidates = {}
        if dest.is_file():
            evidence = json.loads(dest.read_bytes())
            if (evidence["instance"], evidence["panel_sha256"], evidence["base_commit"],
                evidence["production_patch_sha256"]) != (instance, digest, panel["base_commit"], panel["patch_sha256"]):
                raise ValueError("Behavior comparison evidence differs from the assigned revision or panel")
            expected = {v["id"]: (v["role"], v["sha256"]) for v in panel["variants"]}
            actual = {v["id"]: (v["role"], v["sha256"]) for v in evidence["variants"]}
            if (len(actual) != len(evidence["variants"]) or len(expected) != len(panel["variants"])
                    or any(expected.get(key) != value for key, value in actual.items())):
                raise ValueError("Behavior comparison variants differ from assigned variants")
            if evidence.get("status") == "reference_control_failed":
                # Even a historical report carrying old derived scores earns no paired outcome.
                evidence = {"status": "reference_control_failed"}
            else:
                # An incomplete calibration still has the originally assigned denominator.
                evidence["variants"].extend({**v, "status": "unmeasured"} for v in panel["variants"]
                                            if v["id"] not in actual)
                score_panel(evidence)
            for row in evidence.get("candidates", []):
                key = identity(row)
                if key[0] != instance:
                    raise ValueError("Behavior comparison candidate belongs to a different instance")
                frozen = entries.get(key)
                if key in candidates or frozen is None or any(row[k] != frozen[k] for k in ("candidate_sha256", "report_sha256")):
                    raise ValueError("Behavior comparison candidate differs from freeze")
                stored = json.loads((root / "frozen" / frozen["report"]).read_bytes())
                if (stored["base_commit"], stored["patch_sha256"], stored.get("image_id") or stored.get("image")) != (
                        panel["base_commit"], panel["patch_sha256"], evidence["image_id"]):
                    raise ValueError("Behavior comparison and frozen candidate disagree on revision or image")
                candidates[key] = row
        reference = evidence.get("developer_reference", {})
        if reference and reference.get("instance") != instance:
            raise ValueError("Behavior comparison developer reference belongs to a different instance")
        selectors = reference.get("developer_relevant_tests", [])
        declared = reference.get("developer_tests", selectors)
        if (len(set(selectors)) != len(selectors) or len(set(declared)) != len(declared)
                or not set(selectors).issubset(declared)):
            raise ValueError("Invalid or duplicate developer selectors in behavior comparison")
        if reference.get("p2p", {}).get("passed") and "reference_by_selector" in reference:
            qualified = {s for s, val in reference["reference_by_selector"].items() if val.get("behavioral_candidate")}
            if set(selectors) != qualified:
                raise ValueError("Developer selector set differs from F2P-qualified references")
        for model in plan.models:
            for arm in arms:
                key = (instance, model.model, arm)
                row = candidates.get(key)
                faults = compare_faults(panel, evidence, row, selectors)
                counts = Counter(f["category"] for f in faults)
                output["comparisons"].append({
                    "instance": instance, "model": model.model, "arm": arm, "panel_sha256": digest,
                    "candidate_sha256": entries.get(key, {}).get("candidate_sha256"),
                    "evidence": str(dest.relative_to(root)) if dest.is_file() else None,
                    "panel_status": evidence.get("status", "not_measured"),
                    "developer_reference_status": reference.get("status", "not_measured"),
                    "developer_selectors": selectors, "declared_developer_selectors": declared,
                    "developer_patch_sha256": reference.get("developer_patch_sha256"),
                    "assigned_partial_fixes": len(faults), "faults": faults,
                    "counts": {c: counts[c] for c in CATEGORIES}})
    write_json(root / "behavior-overlap.json", output)
    return "behavior-overlap.json"
