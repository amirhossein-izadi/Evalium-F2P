"""Resolve and validate a single generation request before creating artifacts."""
from dataclasses import dataclass

from ...config.dependencies import QUALITY, SUBMISSION, require
from ...config.writer import WriterIntervention, validate_draft_policy, validate_exploration_budget
from ...models.provider import ITERATIONS_PER_TURN, TURNS
from ..context.access_context import DraftAccess, GROUNDED_WRITER_MODES
from ...config.arms import validate_hardening_arms, validate_trial


@dataclass(frozen=True)
class DraftPlan:
    flags: tuple[WriterIntervention, ...]
    protocol: str
    access: DraftAccess
    limit: int
    direct: bool
    base_examples: bool

    @property
    def shared_repair(self):
        return self.protocol == "repair_probe"

    @property
    def grounded(self):
        return self.access in GROUNDED_WRITER_MODES

    @property
    def adaptive(self):
        return self.access == "grounded_v3"

    def validate(self, arms, judge_provider, calibration_draft):
        flags = self.flags
        validate_draft_policy(flags, self.access, self.limit)
        validate_trial(flags, self.protocol, arms)
        validate_hardening_arms(flags, self.protocol, "judge" in arms, arms=arms, judge_provider=judge_provider)
        require(flags, SUBMISSION, QUALITY)
        if "draft_quality" in flags and (self.shared_repair or not self.direct or calibration_draft is not None):
            raise ValueError("draft_quality requires a fresh direct draft without a second repair policy")
        if self.shared_repair and self.limit < 2:
            raise ValueError("Shared probe repair needs one draft dispatch and one repair dispatch")
        validate_exploration_budget(flags, self.limit)
        if self.limit < 1:
            raise ValueError("Draft dispatch limit must be positive")


def prepare_plan(*, flags, protocol, access, dispatch_limit, draft_limit, direct, base_examples,
                 arms, judge_provider, calibration_draft):
    if dispatch_limit < 2:
        raise ValueError("Shared per-stage dispatch limit must be at least 2")
    # Preserve the two SDK turns: exploration must leave room for forced resubmission.
    if draft_limit is None:
        draft_limit = TURNS * ITERATIONS_PER_TURN
    plan = DraftPlan(tuple(flags), protocol, access, draft_limit, direct, base_examples)
    plan.validate(arms, judge_provider, calibration_draft)
    return plan
