"""Identify a writer from its exact expanded intervention sequence."""
from ..strategies import DesignStrategy, RepairStrategy
from .catalog import DIRECT, DIRECT_JOINT, PLANNED, PROFILES, TOOL_CATALOGS, PhasedWriter


def describe_interventions(flags):
    flags = tuple(flags)
    recipe = next((name for name, options in PROFILES.items() if options == flags), "custom")
    if flags in (DIRECT, DIRECT_JOINT):
        return {"recipe": recipe, "design": "direct", "repair": RepairStrategy.from_flags(flags)}
    if flags[:len(PLANNED)] != PLANNED:
        return {"recipe": "explicit" if flags else "default"}
    catalog = next((k for k, v in TOOL_CATALOGS.items() if v and v[0] in flags), "stable")
    policy = PhasedWriter(profile="plan-then-write-v1", design=DesignStrategy.from_flags(flags),
                          repair=RepairStrategy.from_flags(flags), tool_catalog=catalog)
    if tuple(policy.interventions()) != flags:
        return {"recipe": "explicit"}
    return {"recipe": recipe, "design": policy.design, "repair": policy.repair, "tool_catalog": policy.tool_catalog}
