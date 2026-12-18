"""Select writing guidance from public evidence after investigation."""
from ...config.strategies import DesignStrategy
from ..prompts.rendering import handoff_message


def writing_instruction(status, flags=(), decision=None, plan=None, *, lookup=False):
    design = DesignStrategy.from_flags(flags)
    key = "write_fallback" if status == "fallback" else "write_from_plan"
    text = handoff_message(key)
    if "post_plan_lookup" in flags:
        lookup_key = "check_plan" if "reserve_plan_lookup" in flags else "lookup_once"
        text += handoff_message(lookup_key if lookup else "submit_now")
    if "negative_contract" in flags:
        text += handoff_message("negative_contract")
    # These prompts require no claims from the plan, even on fallback.
    if design is DesignStrategy.CONTRACT_PAIR:
        text += "\n" + handoff_message("contract_pair")
        if "scoped_oracle" in flags:
            text += "\n" + handoff_message("scoped_oracle")
    if status != "ready":
        return text

    # Keep the factor order independent of flag order in the manifest.
    if design is DesignStrategy.COUNTEREXAMPLE:
        text += handoff_message("apply_challenge")
    elif design is not DesignStrategy.CONTRACT_PAIR:
        for factor in design.flags:
            text += "\n" + handoff_message(factor)
    if "branch_counterexample" in flags and decision["enabled"]:
        focus = decision["focus"]
        cue = "an input boundary or alternative outcome"
        if focus and focus["path"] == plan["location"]:
            cue = f"{focus['kind']} around new line {focus['line']}"
        text += handoff_message("output_check", cue=cue)
    if "contrast_assertions" in flags:
        cue = decision["contrasts"].get(plan["location"])
        if cue:
            return text + handoff_message("contrast_check", line=cue["line"],
                                          axis=handoff_message("axis_" + cue["axis"]))
    if {"distinguishing_input", "contrast_assertions"}.intersection(flags):
        focus = decision["focus"]
        if focus and focus["path"] == plan["location"]:
            from .output_routes import input_strategy

            text += handoff_message("input_check", strategy=handoff_message(input_strategy(focus, plan)))
    return text
