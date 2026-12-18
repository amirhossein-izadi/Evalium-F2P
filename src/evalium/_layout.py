"""Stable import and fingerprint names for modules moved out of the flat layout."""
from importlib import import_module
import sys


def _group(old, new, names):
    return {old + name: new + "." + name for name in names.split()}


# Old module names are also keys in historical prompt manifests. Keep those
# keys stable, while resolving every digest against the implementation.
_GEN = "generation."
MOVED = {
    "generation.interventions": "config.writer",
    **_group(_GEN, "generation.design", "contrast_inputs counterexamples oracle_scope output_routes"),
    **_group("", "models", "provider model_routes"),
    **_group(_GEN, "models", "model request_policy reasoning_history compaction usage"),
    **_group(_GEN, "generation.context", "writer_context access_context access_routes trace_context "
             "trace_selection api_contracts api_evidence path_contract"),
    **_group(_GEN, "generation.pipeline", "runtime diagnostics handoff"),
    **_group(_GEN, "generation.submission", "public_surface submission_recovery"),
    **_group(_GEN, "generation.repair", "draft_quality failure_repair repair_loop repair_progress "
             "observable_repair joint_repair adaptive_joint branch_repair branch_contract "
             "setup_import teardown shared_repair"),
    **_group(_GEN, "generation.revision", "refinement refinement_trial triage scenario coverage_context "
             "behavior_judge contract_review"),
    "contrast": "generation.revision.contrast",
    **_group(_GEN, "generation.candidates", "selection final_selection behavioral_selection saturation"),
    **_group(_GEN, "generation.rivals", "hardening contract_probe assertion_repair edit_bindings "
             "edit_identity gap_assertions gap_edits guard_edits review_probes rival_inputs "
             "rival_validation saturated training_edits"),
    "auxiliary": "models.auxiliary",
    "discrimination.outcomes": "scoring.outcomes",
    **_group("", "research", "cohort_screen sampling behavior_overlap paired_discrimination "
             "developer_backfill study"),
    **_group("", "research.review", "review_calibration review_checkpoint semantic_judge"),
    "review": "research.review.packets",
    **_group("", "orchestration", "cohort verified"),
    **_group("", "repository", "case panels patch_coordinates"),
    "images": "environments.images",
    **_group("", "execution", "sandbox clock_replay"),
    **_group("", "scoring", "evaluation coverage oracles assertion_profile"),
}


def legacy_module(name):
    """Alias a requested legacy name without eagerly loading unrelated subsystems."""
    target = MOVED[name.removeprefix("evalium.")]
    sys.modules[name] = import_module("evalium." + target)


def implementation_path(path):
    module = path.removesuffix(".py").replace("/", ".")
    if module in MOVED:
        return MOVED[module].replace(".", "/") + ".py"
    return path
