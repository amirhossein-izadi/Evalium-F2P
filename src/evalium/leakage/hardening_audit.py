"""Verify hardening decisions and reviewer evidence."""
from .adaptive import verify_adaptive
from .traces import _json


def _hardening_errors(stage):
    from ..artifacts import sha
    from ..generation.rivals.hardening import promotion, verify_measurement
    from ..generation.rivals.assertion_repair import verify_repair

    try:
        ledger = _json(stage / "hardening.json")
        screened = _json(stage / "screening.json")
        report = _json(stage / "report.json")
        rows = ledger["attempts"]
        if not rows or len(rows) != len(screened) or report["hardening"] != ledger:
            raise ValueError("incomplete hardening history")
        offered = {edit["id"] for edit in ledger["offered_edits"]}
        expected = offered if any(row["reference_eligible"] for row in rows) else set()
        protocol = report["generation"].get("protocol", {})
        v2 = "hardening_v2" in protocol.get("writer_interventions", [])
        if "adaptive_hardening" in protocol.get("writer_interventions", []):
            verify_adaptive(stage, protocol, _json(stage / "usage.json"), ledger)
        if v2 and sha((stage / "behavior-review.json").read_bytes()) != protocol["review_sha256"]:
            raise ValueError("Review identity mismatch")
        version = "public-rivals-no-loss-v2" if v2 else "public-rivals-no-loss-v1"
        if (ledger["protocol"] != version or len(offered) != len(ledger["offered_edits"])
                or set(ledger["controls"]) != expected
                or any(control["revision"] != "head" for control in ledger["controls"].values())):
            raise ValueError("inconsistent hardening control inventory")
        incumbent = rows[0]
        repairs = 0
        isolated = "isolated_assertions" in report["generation"].get("protocol", {}).get("writer_interventions", [])
        if isolated != ("automatic_repairs" in ledger):
            raise ValueError("Mismatched repair policy")
        for index, (row, screen) in enumerate(zip(rows, screened, strict=True)):
            path = stage / row["artifact"]
            if path.parent != stage or path.is_symlink() or sha(path.read_bytes()) != row["sha256"]:
                raise ValueError("hardening candidate mismatch")
            if "assertion_repair" in screen:
                repairs += 1
                verify_repair(stage, incumbent, screened[index-1] if index else None, screen, repairs)
            elif row["artifact"].startswith("repair-"):
                raise ValueError("Missing repair evidence")
            verify_measurement(row, screen, ledger["controls"])
            if index:
                decision = promotion(incumbent, row)
                if protocol.get("adaptive_decision") == "guided_fallback":
                    from ..generation.rivals.hardening import guided_promotion

                    decision = guided_promotion(incumbent, row, screened)
                elif v2:
                    from ..generation.rivals.saturated import saturated_decision

                    decision = saturated_decision(decision, stage, incumbent, row, screened,
                                                  ledger["controls"], protocol["review_sha256"])
                if ("gap_assertions" in protocol.get("writer_interventions", [])
                        and protocol.get("adaptive_decision") != "guided_fallback"):
                    from ..generation.rivals.gap_assertions import verify_gain
                    decision = verify_gain(
                        decision, stage, incumbent, row, allow_fixtures="qualification" in ledger
                    )
                if row["promotion"] != decision:
                    raise ValueError("hardening promotion mismatch")
                if decision["promoted"]:
                    incumbent = row
        if repairs != ledger.get("automatic_repairs", 0):
            raise ValueError("Invalid repair count")
        if (ledger["selected"] != incumbent["artifact"] or ledger["selected_sha256"] != incumbent["sha256"]
                or report["candidate_sha256"] != incumbent["sha256"]
                or report["generation"]["selected"] != incumbent["artifact"]
                or sha((stage / "selected.py").read_bytes()) != incumbent["sha256"]):
            raise ValueError("hardening selection mismatch")
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        return [f"{stage.parent.name}/{stage.name}: invalid hardening evidence ({type(exc).__name__})"]
    return []
