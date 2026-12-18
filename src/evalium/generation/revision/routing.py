"""Measure training opportunities before opening a revision conversation."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...artifacts import sha, write_json
from ...config.writer import HARDENING_ARMS

if TYPE_CHECKING:
    from ..rivals.hardening import Hardening


@dataclass(frozen=True)
class ReviewRoute:
    hardening: "Hardening | None" = None
    decision: str | None = None
    measured: str | None = None
    v2: bool = False

    @property
    def skip(self):
        return self.decision in {"no_rivals", "no_confirmed_gap", "all_detected"}

    def provenance(self):
        fields = {}
        if self.hardening and self.hardening.qualification is not None:
            from ..rivals.rival_validation import proof_digest

            fields["qualification_sha256"] = proof_digest(self.hardening.qualification)
        if self.decision:
            fields.update(adaptive_decision=self.decision, measured_opportunity=self.measured)
        return fields


def _rivals(sandbox, flags, v2):
    from ..rivals.training_edits import training_rivals

    if "behavioral_rivals" in flags:
        return training_rivals(sandbox, targeted=True, behavioral=True)
    if "targeted_rivals" in flags:
        return training_rivals(sandbox, targeted=True)
    return training_rivals(sandbox, diverse=True) if v2 else training_rivals(sandbox)


def prepare_review(sandbox, output, arm, draft, anchor, settings, provider):
    flags = draft.provenance.get("writer_interventions", ())
    v2 = arm in HARDENING_ARMS and "hardening_v2" in flags
    if arm not in HARDENING_ARMS or settings.protocol != "hardening":
        return ReviewRoute(v2=v2)
    from ..rivals.hardening import Hardening, review_policy, route_review

    hardening = Hardening(sandbox, output, rivals=_rivals(sandbox, flags, v2), isolated="isolated_assertions" in flags)
    hardening.gap_assertions = "gap_assertions" in flags
    if "adaptive_hardening" not in flags:
        return ReviewRoute(hardening, v2=v2)
    first = hardening.measure(anchor)
    if "behavioral_rivals" in flags:
        from ..rivals.rival_validation import qualify

        first = qualify(hardening, first, anchor)
    hardening.rows.append(first)
    measured = review_policy(first, hardening.controls)
    decision = route_review(measured, arm, flags)
    route = ReviewRoute(hardening, decision, measured, v2)
    if decision != "review_gap":
        review = {"status": "skipped", "reason": decision, "dispatches": 0, "model": provider.model}
        write_json(output / "behavior-review.json", review)
        hardening.review_sha = sha((output / "behavior-review.json").read_bytes())
    if route.skip:
        from ..candidates.saturation import skipped_usage

        hardening.save(first)
        write_json(output / "usage.json", {**skipped_usage(provider.model), "skip_reason": decision,
                                           "dispatch_limit": settings.dispatch_limit})
        write_json(output / "protocol.json", {
            **draft.provenance, "arm": arm, "draft_sha256": anchor["sha256"],
            "review_sha256": hardening.review_sha, "adaptive_decision": decision,
            "measured_opportunity": measured,
            "common_coverage_targets": draft.targets, "uncovered_changed_lines_shown": [],
            "uncovered_changed_branches_shown": [],
        })
    return route
