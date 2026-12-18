"""Versioned writer profiles. Preserve intervention order for frozen studies."""
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..strategies import DesignStrategy, RepairStrategy

BASE = (
    "draft_quality", "recover_submissions", "api_contracts", "single_submission",
    "failure_repair", "iterative_repair", "progress_repair", "deduplicate_submissions",
)
DIRECT = (*BASE, "final_submission")
PLANNED = (*DIRECT, "phased_draft")
DIRECT_JOINT = (*BASE, *RepairStrategy.JOINT.flags)
TOOL_CATALOGS = {
    "stable": (),
    "dynamic": ("dynamic_tools",),
    "stable-through-repair": ("stable_repair",),
}


class PhasedWriter(BaseModel):
    """Stage choices for the plan-then-write protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    profile: Literal["plan-then-write-v1", "phased-v1"]
    design: DesignStrategy = DesignStrategy.STANDARD
    repair: Literal[RepairStrategy.PROGRESS, RepairStrategy.OBSERVABLE, RepairStrategy.JOINT,
                    RepairStrategy.ADAPTIVE, RepairStrategy.BRANCH] = RepairStrategy.PROGRESS
    tool_catalog: Literal["stable", "dynamic", "stable-through-repair"] = "stable"

    def interventions(self):
        return [*PLANNED, *self.design.flags, *self.repair.flags, *TOOL_CATALOGS[self.tool_catalog]]


PROFILES = {
    "direct-draft-v1": DIRECT,
    "plan-then-write-v1": PLANNED,
    "primary-case-first-v1": (*PLANNED, *DesignStrategy.PRIMARY_FIRST.flags),
    "contract-pair-v1": (*PLANNED, *DesignStrategy.CONTRACT_PAIR.flags),
    "planned-joint-repair-v1": (*PLANNED, *RepairStrategy.JOINT.flags, "stable_repair"),
    "direct-joint-repair-v1": DIRECT_JOINT,
}
ALIASES = {
    "direct-v1": "direct-draft-v1",
    "phased-v1": "plan-then-write-v1",
    "primary-first-v1": "primary-case-first-v1",
    "phased-joint-v1": "planned-joint-repair-v1",
    "fixed-joint-v1": "direct-joint-repair-v1",
}
