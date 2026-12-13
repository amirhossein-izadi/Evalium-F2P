"""Independently selectable writer and evaluation interventions."""

from typing import Literal

WriterIntervention = Literal[
    "contract_hardening", "adaptive_hardening", "explore_draft", "native_single_call", "single_submission", "public_surface",
    "recover_submissions", "api_contracts",
    "iterative_repair", "progress_repair", "retain_trigger", "restore_teardown", "prerequisite_checks",
    "failure_repair", "draft_quality", "check_test", "focused_refinement", "qualified_fallback", "api_change_diagnostics", "coverage_context", "skip_saturated",
    "behavioral_selection", "paired_focus", "isolated_assertions", "final_submission", "hardening_v2", "deduplicate_submissions",
]
