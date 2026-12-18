"""Summarize resolved experiment settings without modifying the frozen manifest."""
from ..benchmark import MATCHED_CALLS
from ..config.arms import generation_arms
from ..config.profiles import describe_interventions
from ..config.writer import investigation_limit, stable_catalog


def describe(plan, manifest):
    flags = plan.writer_interventions
    matched = plan.judge or plan.refinement_protocol != "legacy"
    limit = (plan.calls_per_stage or MATCHED_CALLS) if matched else None
    phased = "phased_draft" in flags
    arms = generation_arms(contrast=plan.contrast != "off", judge=plan.judge,
                           refinement_protocol=plan.refinement_protocol, writer_interventions=flags)
    return {
        "instances": plan.instances,
        "models": [{"model": model.model, "budget_usd": model.budget_usd,
                    "settings": model.writer_settings.model_dump(exclude_none=True)
                    if model.writer_settings else "worker defaults"} for model in plan.models],
        "context": plan.draft_access_context,
        "planning": {
            "phased": phased,
            "stable_tool_catalog": stable_catalog(flags),
            "investigation_calls_within_draft": investigation_limit(limit, flags) if phased and limit else None,
        },
        "writer": describe_interventions(flags),
        "draft_calls_including_repair": limit,
        "refinement_protocol": plan.refinement_protocol,
        "arms": arms,
        "refinement_calls_per_arm": limit,
        "selection": "behavioral_selection" if "behavioral_selection" in flags else
                     "hardening incumbent and standard arms" if plan.refinement_protocol == "hardening" else
                     "behavioral candidates preserving changed coverage per arm",
        "post_freeze": {"panels": list(manifest["panel_hashes"]), "compare_originals": plan.compare_originals,
                        "semantic_judges": [j.label for j in plan.semantic_judges]},
        "maximum_estimated_budget_usd": manifest["maximum_estimated_budget_usd"],
        "writer_interventions": flags,
    }
