"""Verify the decision to spend or retain the pre-freeze review budget."""
import json

from ..artifacts import sha


def _json(path):
    return json.loads(path.read_bytes())


def verify_adaptive(stage, protocol, usage, ledger):
    from ..generation.rivals.hardening import review_policy, route_review, verify_measurement
    from ..generation.candidates.saturation import skipped_usage

    first = ledger["attempts"][0]
    screens = _json(stage / "screening.json")
    flags = protocol["writer_interventions"]
    control = stage.name == "hardening_control" and bool({"paired_hardening", "writer_hardening"}.intersection(flags))
    if ((stage.name != "judge" and not control) or protocol["arm"] != stage.name
            or not {"adaptive_hardening", "hardening_v2"} <= set(protocol["writer_interventions"])
            or type(usage["dispatch_limit"]) is not int or usage["dispatch_limit"] < 1
            or type(usage["dispatch_count"]) is not int
            or not 0 <= usage["dispatch_count"] <= usage["dispatch_limit"]):
        raise ValueError("Invalid adaptive hardening stage")
    if ("behavioral_rivals" in flags) != ("qualification" in ledger):
        raise ValueError("Incorrect public validation protocol")
    if "behavioral_rivals" in flags:
        from ..generation.rivals.rival_validation import proof_digest, verify_qualification

        if protocol["qualification_sha256"] != proof_digest(ledger["qualification"]):
            raise ValueError("Rival validation evidence changed")
        verify_qualification(stage, ledger, screens[0])
    if first["reference_eligible"]:
        offered = [edit["id"] for edit in ledger["offered_edits"]]
        if len(set(offered)) != len(offered) or set(offered) != set(ledger["controls"]):
            raise ValueError("Missing adaptive training controls")
    verify_measurement(first, screens[0], ledger["controls"])
    measured = review_policy(first, ledger["controls"])
    decision = route_review(measured, stage.name, flags)
    if ({"paired_hardening", "writer_hardening", "guided_fallback", "compact_review"}.intersection(flags)
            and decision not in {"no_rivals", "all_detected", "no_confirmed_gap"}
            and protocol["measured_opportunity"] != measured):
        raise ValueError("Incorrect measured opportunity")
    review = _json(stage / "behavior-review.json")
    if (protocol["adaptive_decision"] != decision or protocol["draft_sha256"] != first["sha256"]
            or sha((stage / "behavior-review.json").read_bytes()) != protocol["review_sha256"]):
        raise ValueError("Adaptive review evidence mismatch")
    if decision == "review_gap":
        if "contract_hardening" in protocol["writer_interventions"]:
            from ..generation.rivals.contract_probe import probe_status, verified_feedback

            keys = [key for key in offered if first["outcomes"].get(key) == "accepted"]
            if keys != review.get("survivors"):
                raise ValueError("Training survivor inventory changed")
            if "proof" in review:
                edit = review["edit"]
                if (type(edit) is not int or not 1 <= edit <= len(keys)
                        or keys[edit - 1] != review["proof"]["rival_id"]
                        or review["status"] != probe_status(review, first)):
                    raise ValueError("Unsupported training contract")
            elif review["status"] == "confirmed":
                raise ValueError("Missing training contract proof")
            if review["status"] == "confirmed" and verified_feedback(review) not in protocol["revision_prompt"]:
                raise ValueError("Missing verified contract feedback")
        separate = stage / "reviewer/usage.json"
        reviewer_usage = _json(separate) if separate.exists() else usage
        if "compact_review" in flags and (review.get("review_mode") != "compact"
                or review.get("dispatch_index") != 0 or "effort" not in review):
            raise ValueError("Missing compact review accounting")
        if (review["dispatches"] != 1 or review["status"] == "skipped"
                or review["model"] != reviewer_usage["model"] or reviewer_usage["dispatch_count"] < 1
                or (separate.exists() and reviewer_usage["dispatch_count"] != 1)):
            raise ValueError("Missing gap review")
        return
    if (review != {"status": "skipped", "reason": decision, "dispatches": 0, "model": usage["model"]}
            or (stage / "reviewer").exists()):
        raise ValueError("Unexpected reviewer dispatch")
    if decision in {"guided_fallback", "unreviewed_gap"}:
        targets = protocol["common_coverage_targets"]
        if (not usage["dispatch_count"] or not protocol["revision_prompt"]
                or protocol["uncovered_changed_lines_shown"] != targets["lines"]["targets"]
                or protocol["uncovered_changed_branches_shown"] != targets["branches"]["targets"]):
            raise ValueError("Missing writer-only revision evidence")
        return
    if decision == "repair_reference":
        if not usage["dispatch_count"]:
            raise ValueError("Missing repair dispatch")
        return
    expected = {**skipped_usage(usage["model"]), "skip_reason": decision, "dispatch_limit": usage["dispatch_limit"]}
    draft = stage.parent / "draft"
    if (usage != expected or ledger["selected_sha256"] != first["sha256"]
            or ledger["selected"] != first["artifact"]
            or protocol["uncovered_changed_lines_shown"] or protocol["uncovered_changed_branches_shown"] or len(screens) != 1 or len(ledger["attempts"]) != 1
            or "revision_prompt" in protocol or "revision_conversation" in protocol
            or (stage / "trajectory").exists() or (stage / "previews.json").exists()
            or not any({**row, "artifact": screens[0]["artifact"]} == screens[0]
                       for row in _json(draft / "screening.json"))):
        raise ValueError("Unsubstantiated adaptive skip")
