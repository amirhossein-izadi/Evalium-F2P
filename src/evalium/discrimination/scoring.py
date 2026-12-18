"""Score recorded panel observations for generated and developer tests."""

from collections import Counter

from ..developer_selectors import selector_observations
from ..scoring.outcomes import PANEL_REPEATS, outcome, variant_outcome, witness_outcome, witness_relation


def reference_eligibility(behavioral, p2p):
    if behavioral is False or p2p is False:
        return False
    if behavioral is True and p2p is True:
        return True
    return None


def candidate_reference(reference):
    """Read the replayed selector and its shared reference gate."""
    observations = reference.get("observations") or []
    test = observations[0].get("test") if observations else None
    eligible = reference_eligibility(reference.get("behavioral_candidate"),
                                     (reference.get("p2p") or {}).get("passed"))
    return test, None if eligible and not test else eligible


def panel_metrics(variants, records, reference_eligible):
    """Finite-panel identification bounds include all planned variants in each denominator."""
    counts = {}
    bounds = {}
    for role, success in (("partial_fix", "rejected"), ("accepted_control", "accepted")):
        values = Counter()
        for name, variant in variants.items():
            if variant["role"] == role:
                record = records.get(name, {})
                value = record.get("outcome", "unmeasured") if variant.get("status") == "calibrated" else "unmeasured"
                values[value] += 1
        counts[role] = {k: values[k] for k in ("accepted", "rejected", "inconclusive", "unmeasured")}
        total = sum(values.values())
        lower = values[success]
        bounds[role] = {"minimum": lower, "maximum": lower + values["unmeasured"] + values["inconclusive"],
                        "total": total}
    controls = counts["accepted_control"]
    accepts = False if controls["rejected"] else None
    if controls["accepted"] == bounds["accepted_control"]["total"]:
        accepts = True
    faulty = bounds["partial_fix"]
    score = None
    if reference_eligible and accepts and faulty["minimum"] == faulty["maximum"]:
        score = {"rejected": faulty["minimum"], "total": faulty["total"]}
    rates = {role: [row["minimum"] / row["total"], row["maximum"] / row["total"]]
             if row["total"] else None for role, row in bounds.items()}
    wrong, correct = rates["partial_fix"], rates["accepted_control"]
    joint = None
    if reference_eligible is False:
        joint_status = "ineligible_reference"
    elif reference_eligible is None:
        joint_status = "unknown_reference"
    elif controls["rejected"] or counts["partial_fix"]["accepted"]:
        joint, joint_status = False, "failed_panel"
    elif wrong == [1.0, 1.0] and correct == [1.0, 1.0]:
        joint, joint_status = True, "validated"
    else:
        joint_status = "incomplete_panel"
    return {"reference_eligible": reference_eligible, "accepts_controls": accepts,
            "partial_fix_outcomes": counts["partial_fix"], "control_outcomes": controls,
            "identification_bounds": bounds, "partial_fix_score": score,
            "validation_profile": {
                "wrong_detection_bounds": wrong,
                "correct_acceptance_bounds": correct,
                "balanced_accuracy_bounds": [(a + b) / 2 for a, b in zip(wrong, correct, strict=True)]
                if wrong and correct else None,
                "joint_validation": joint,
                "joint_validation_status": joint_status,
            }}


def grade_variant(record, test, variant):
    observations = record.get("observations", [])
    record.pop("disputed_replay", None)
    if variant.get("status") == "disputed" and len(observations) == PANEL_REPEATS:
        record["disputed_replay"] = outcome(observations, test)
    if variant.get("status") != "calibrated" or len(observations) != PANEL_REPEATS:
        record.update(assertion_only_outcome="unmeasured", outcome="unmeasured")
        return
    record["assertion_only_outcome"] = outcome(observations, test)
    record["outcome"] = variant_outcome(observations, test, variant.get("witness", []))


def compare_developer_variants(variants, candidate, developer):
    """Compare observed outcomes on each eligible test pair, without pooling selectors."""
    eligibility = (candidate["reference_eligible"], developer["reference_eligible"])
    if eligibility != (True, True):
        return {"status": "ineligible_reference" if False in eligibility else "unknown_reference"}
    categories = {
        ("rejected", "rejected"): "both_rejected",
        ("rejected", "accepted"): "generated_only_rejected",
        ("accepted", "rejected"): "developer_only_rejected",
        ("accepted", "accepted"): "both_accepted",
    }
    by_role = {"partial_fix": {}, "accepted_control": {}}
    for name, variant in variants.items():
        pair = tuple(row["variants"].get(name, {}).get("outcome") for row in (candidate, developer))
        label = categories.get(pair, "unmeasured_or_inconclusive") if variant["status"] == "calibrated" else "unmeasured_or_inconclusive"
        by_role[variant["role"]].setdefault(label, []).append(name)
    partial = by_role["partial_fix"]
    shared = len(partial.get("both_rejected", []))
    developer_kills = shared + len(partial.get("developer_only_rejected", []))
    return {"status": "compared", "variant_ids_by_outcome": by_role,
            "developer_partial_rejections_matched": shared,
            "developer_partial_rejections_jointly_observed": developer_kills,
            "developer_rejection_recall_on_jointly_observed": shared / developer_kills if developer_kills else None}


def _score_developer(report, variants):
    """Validate developer provenance and score each selector independently."""
    reference = report["developer_reference"]
    if reference["instance"] != report["instance"]:
        raise ValueError("Developer evidence and panel target different instances")
    for variant in variants.values():
        developer = variant.get("developer", {})
        if not developer:
            continue
        expected = {"instance": report["instance"], "image_id": report.get("image_id"),
                    "developer_patch_sha256": reference.get("developer_patch_sha256"),
                    "variant_sha256": variant.get("sha256")}
        if any(key in developer and value != developer[key] for key, value in expected.items()):
            raise ValueError("Developer observation provenance does not match the measured variant")
        # Old derived values must not survive if raw events or selectors have disappeared.
        developer.pop("outcomes", None)
    measured = {}
    for test in reference.get("developer_tests", reference.get("developer_relevant_tests", [])):
        records = {}
        for name, variant in variants.items():
            developer = variant.get("developer", {})
            if developer.get("status") != "measured" or not developer.get("observations"):
                continue
            record = {"observations": selector_observations(developer["observations"], test)}
            grade_variant(record, test, variant)
            records[name] = record
            developer.setdefault("outcomes", {})[test] = record["outcome"]
        selector_reference = (reference.get("reference_by_selector") or {}).get(test) or {}
        eligible = reference_eligibility(selector_reference.get("behavioral_candidate"),
                                         (reference.get("p2p") or {}).get("passed"))
        measured[test] = {**panel_metrics(variants, records, eligible), "variants": {
            key: {k: v for k, v in rec.items() if k != "observations"} for key, rec in records.items()}}
    return measured


def score_panel(report):
    """Regrade both origins from raw observations. Never promote missing evidence to a kill."""
    dual = (report.get("scoring_protocol") in {"shared-origin-two-witness-v1", "shared-origin-two-witness-v2"}
            or "confirmation_sha256" in report or "confirmation_reference" in report
            or any("confirmation" in v for v in report.get("variants", ())))
    report["scoring_protocol"] = "shared-origin-two-witness-v2" if dual else "shared-origin-witness-v6"
    if report.get("status") == "reference_control_failed":
        return report
    variants = {v["id"]: v for v in report["variants"]}
    if not variants or len(variants) != len(report["variants"]):
        raise ValueError("Missing or duplicate panel variant")
    if {v["role"] for v in variants.values()} != {"accepted_control", "partial_fix"}:
        raise ValueError("Panel must include a partial fix and a correct control")
    witness = report.get("witness_reference", {})
    reference_obs = witness.get("observations", [])
    witness_id = reference_obs[0].get("test") if reference_obs else None
    if dual:
        confirmation_test, valid = candidate_reference(report.get("confirmation_reference") or {})
    for variant in variants.values():
        # Older two-witness replays recorded a veto as calibration_failed.
        # Recover a dispute only from raw runs, never infer a calibrated variant.
        archived_veto = (dual and variant.get("status") == "calibration_failed"
                         and variant.get("calibration_reason") in {"confirmation_accepted", "confirmation_rejected"})
        if variant.get("status") not in {"calibrated", "disputed"} and not archived_veto:
            continue
        expected = "rejected" if variant["role"] == "partial_fix" else "accepted"
        evidence = variant.get("witness", [])
        if (not witness.get("behavioral_candidate") or not witness.get("p2p", {}).get("passed")
                or variant.get("preexisting_panel", {}).get("status") != "passed"
                or len(evidence) != PANEL_REPEATS):
            variant["status"] = "calibration_evidence_failed"
            continue
        first = witness_outcome(evidence, witness_id, witness)
        variant["witness_outcome"] = first
        if first == "rejected" and evidence[0].get("status") == "error":
            variant["calibration_basis"] = "reproduced_base_product_exception"
        if dual:
            extra = variant.get("confirmation", [])
            if (not report.get("confirmation_sha256") or not valid or len(extra) != PANEL_REPEATS):
                variant["status"] = "calibration_evidence_failed"
                continue
            second = witness_outcome(extra, confirmation_test, report["confirmation_reference"])
            relation = witness_relation(first, second)
            variant.update(witness_relation=relation, witness_outcome=first, confirmation_outcome=second)
            if relation == "disputed":
                variant.update(status="disputed", calibration_reason="witness_disagreement")
                continue
        if first != expected or variant["status"] != "calibrated" or (dual and second != expected):
            variant["status"] = "calibration_evidence_failed"
    if dual:
        report["disputed_ids"] = sorted(k for k, v in variants.items() if v["status"] == "disputed")
    for row in report["candidates"]:
        if row["instance"] != report["instance"]:
            raise ValueError("Candidate and calibration target different instances")
        test, eligible = candidate_reference(row.get("reference") or {})
        for name, record in row["variants"].items():
            grade_variant(record, test, variants[name])
        row.update(panel_metrics(variants, row["variants"], eligible))
    if "developer_reference" in report:
        measured = _score_developer(report, variants)
        report["developer_scores"] = measured
        for row in report["candidates"]:
            row["developer_panel_comparison"] = {
                test: compare_developer_variants(variants, row, holdout) for test, holdout in measured.items()
            }
    calibrated = all(v.get("status") == "calibrated" for v in variants.values())
    report["status"] = "complete" if calibrated else "incomplete_panel"
    if policy := report.get("reserve_policy"):
        valid = [v for v in variants.values() if v.get("status") == "calibrated"]
        partials = sum(v["role"] == "partial_fix" for v in valid)
        controls = len(valid) - partials
        report["calibration_yield"] = {
            "attempted": len(variants), "partials": partials, "controls": controls,
            "quota_met": partials >= policy["partial_target"] and controls >= policy["control_target"],
        }
        if not report["calibration_yield"]["quota_met"]:
            report["status"] = "incomplete_panel"
    return report
