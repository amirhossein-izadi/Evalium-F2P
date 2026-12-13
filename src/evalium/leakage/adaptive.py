"""Verify the decision to spend or retain the pre-freeze review budget."""
import json

from ..case import sha


def _json(path):
    return json.loads(path.read_bytes())


def verify_adaptive(stage, protocol, usage, ledger):
    from ..generation.hardening import review_policy, verify_measurement
    from ..generation.saturation import skipped_usage

    first = ledger["attempts"][0]
    screens = _json(stage / "screening.json")
    if (stage.name != "judge" or protocol["arm"] != "judge"
            or not {"adaptive_hardening", "hardening_v2"} <= set(protocol["writer_interventions"])
            or type(usage["dispatch_limit"]) is not int or usage["dispatch_limit"] < 1
            or type(usage["dispatch_count"]) is not int
            or not 0 <= usage["dispatch_count"] <= usage["dispatch_limit"]):
        raise ValueError("Invalid adaptive hardening stage")
    if first["reference_eligible"]:
        offered = [edit["id"] for edit in ledger["offered_edits"]]
        if len(set(offered)) != len(offered) or set(offered) != set(ledger["controls"]):
            raise ValueError("Missing adaptive training controls")
    verify_measurement(first, screens[0], ledger["controls"])
    decision = review_policy(first, ledger["controls"])
    review = _json(stage / "behavior-review.json")
    if (protocol["adaptive_decision"] != decision or protocol["draft_sha256"] != first["sha256"]
            or sha((stage / "behavior-review.json").read_bytes()) != protocol["review_sha256"]):
        raise ValueError("Adaptive review evidence mismatch")
    if decision == "review_gap":
        if "contract_hardening" in protocol["writer_interventions"]:
            from ..generation.contract_probe import probe_status, verified_feedback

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
        if (review["dispatches"] != 1 or review["status"] == "skipped"
                or review["model"] != reviewer_usage["model"] or reviewer_usage["dispatch_count"] < 1
                or (separate.exists() and reviewer_usage["dispatch_count"] != 1)):
            raise ValueError("Missing gap review")
        return
    if (review != {"status": "skipped", "reason": decision, "dispatches": 0, "model": usage["model"]}
            or (stage / "reviewer").exists()):
        raise ValueError("Unexpected reviewer dispatch")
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
