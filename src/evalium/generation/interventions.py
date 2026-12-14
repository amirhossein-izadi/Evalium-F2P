"""Independently selectable writer and evaluation interventions."""

from typing import Literal

HARDENING_ARMS = {"judge", "hardening_control"}


def validate_hardening(flags):
    if "behavioral_rivals" in flags and not {
        "targeted_rivals", "guided_fallback", "writer_hardening", "gap_assertions"
    }.issubset(flags):
        raise ValueError("behavioral_rivals requires targeted writer hardening, assertion checks and Guided fallback")
    if "writer_hardening" in flags and ("adaptive_hardening" not in flags or
            {"contract_hardening", "paired_hardening", "compact_review"}.intersection(flags)):
        raise ValueError("writer_hardening requires adaptive hardening without a reviewer")
    if {"targeted_rivals", "gap_assertions"}.intersection(flags) and "adaptive_hardening" not in flags:
        raise ValueError("Targeted edits and assertion checks require adaptive hardening")
    if "guided_fallback" in flags and "adaptive_hardening" not in flags:
        raise ValueError("guided_fallback requires adaptive_hardening")
    if {"paired_hardening", "compact_review"}.intersection(flags) and "contract_hardening" not in flags:
        raise ValueError("paired_hardening and compact_review require contract_hardening")


def validate_draft_policy(flags, mode, calls):
    if "traced_setup" in flags and mode not in {"dynamic", "grounded_v3"}:
        raise ValueError("traced_setup requires dynamic or grounded_v3")
    if {"open_writing", "phase_only", "counterexample_plan", "stable_tools"}.intersection(flags) and "phased_draft" not in flags:
        raise ValueError("Phase ablations require phased_draft")
    if "counterexample_plan" in flags and "phase_only" in flags:
        raise ValueError("Counterexamples need a structured plan")
    if "phased_draft" in flags:
        if "iterative_repair" not in flags or "explore_draft" in flags:
            raise ValueError("phased_draft requires iterative_repair without explore_draft")
        if calls is not None and calls < 4:
            raise ValueError("phased_draft needs four calls for lookup, plan, submission and repair")


WriterIntervention = Literal[
    "counterexample_plan", "stable_tools",
    "phased_draft", "traced_setup", "open_writing", "phase_only",
    "behavioral_rivals", "writer_hardening", "targeted_rivals", "gap_assertions",
    "paired_hardening", "guided_fallback", "compact_review",
    "contract_hardening", "adaptive_hardening", "explore_draft", "native_single_call", "single_submission", "public_surface",
    "recover_submissions", "api_contracts",
    "iterative_repair", "progress_repair", "retain_trigger", "restore_teardown", "prerequisite_checks",
    "failure_repair", "draft_quality", "check_test", "focused_refinement", "qualified_fallback", "api_change_diagnostics", "coverage_context", "skip_saturated",
    "behavioral_selection", "paired_refinement", "paired_focus", "isolated_assertions", "final_submission", "hardening_v2", "deduplicate_submissions",
]
