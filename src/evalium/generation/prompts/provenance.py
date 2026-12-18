"""Version the implementation associated with each enabled prompt policy."""
from hashlib import sha256
from importlib.resources import files

from ..._layout import implementation_path
from ...config.writer import stable_catalog


def _digest(name):
    return sha256(files("evalium").joinpath(implementation_path(name)).read_bytes()).hexdigest()


def _sources(*paths):
    return {path: _digest(path) for path in paths}


def _generation(*paths):
    # These older groups expose generation-relative keys in published manifests.
    return {path: _digest("generation/" + path) for path in paths}


def _handoff(manifest, flags):
    manifest["phase_only"] = "phase_only" in flags
    for option in ("post_plan_lookup", "reserve_plan_lookup", "negative_contract"):
        if option in flags:
            manifest[option] = True
    manifest["open_writing"] = "open_writing" in flags
    manifest["counterexample_plan"] = "counterexample_plan" in flags
    manifest["stable_tools"] = stable_catalog(flags)
    for option in ("adaptive_counterexample", "branch_counterexample", "stable_repair", "distinguishing_input"):
        manifest[option] = option in flags
    pins = _sources("generation/handoff.py", "generation/model.py", "generation/runtime.py",
                    "generation/design/instructions.py", "generation/counterexamples.py",
                    "generation/design/counterexamples.py", "generation/interventions.py", "agent.py")
    manifest["handoff_sha256"] = pins
    if manifest["stable_repair"]:
        pins.update(_sources("generation/draft_quality.py", "generation/repair_loop.py"))
    for option in ("oracle_design", "input_partition", "oracle_selection", "primary_case_first", "contract_pair"):
        if option in flags:
            manifest[option] = True
    for option, module in (("scoped_oracle", "oracle_scope"), ("contrast_assertions", "contrast_inputs")):
        if option in flags:
            manifest[option] = True
            pins.update(_sources(f"generation/{module}.py", f"generation/design/{module}.py"))
    if {"branch_counterexample", "distinguishing_input", "contrast_assertions"}.intersection(flags):
        pins.update(_sources("generation/output_routes.py", "generation/design/output_routes.py",
                             "sandbox.py", "patch_coordinates.py"))


# One intervention can pin several files under independent legacy digest keys.
REPAIR_MODULES = (
    ("iterative_repair", "repair_loop"),
    ("progress_repair", "repair_progress", "path_contract", "repair_assertion_sites", "setup_import"),
    ("observable_repair", "observable_repair"),
    ("joint_repair", "joint_repair"),
    ("adaptive_joint_repair", "adaptive_joint_repair"),
    ("branch_repair", "branch_repair", "branch_contract"),
    ("restore_teardown", "restore_teardown"),
)
MODULE_ALIASES = {"repair_assertion_sites": "observable_repair", "adaptive_joint_repair": "adaptive_joint",
                  "restore_teardown": "teardown"}


def _repair(manifest, flags):
    if "failure_repair" in flags:
        manifest["failure_repair_sha256"] = _generation("failure_repair.py", "prompts/rendering.py")
    for option, *keys in REPAIR_MODULES:
        if option in flags:
            for key in keys:
                manifest[key + "_sha256"] = _digest(f"generation/{MODULE_ALIASES.get(key, key)}.py")
    if "setup_probe" in flags:
        manifest["setup_probe_sha256"] = _sources(
            "generation/tools/setup_probe.py", "generation/repair_loop.py",
            "worker/setup_probe.py", "worker/observe.py", "worker/candidate.py")
    if "prerequisite_checks" in flags:
        manifest["prerequisites_sha256"] = _sources(
            "generation/tools/prerequisites.py", "worker/observe.py", "worker/candidate.py")
    for option in ("public_surface", "api_contracts"):
        if option in flags:
            manifest[option + "_sha256"] = _digest(f"generation/{option}.py")
    if "explore_draft" in flags:
        manifest["draft_exploration_sha256"] = _sources("agent.py", "generation/model.py")
    if "recover_submissions" in flags:
        manifest["submission_recovery_sha256"] = {
            **_generation("model.py", "reasoning_history.py", "submission_recovery.py", "usage.py"),
            **_sources("assertion_profile.py"),
        }
    if "draft_quality" in flags:
        manifest["draft_quality_sha256"] = _sources(
            "generation/draft_quality.py", "generation/refinement.py", "generation/access_routes.py",
            "generation/repair/policy.py", "generation/repair/hints.py", "worker/coverage_metrics.py",
            "failure_paths.py", "worker/exception_context.py", "agent.py")


def _selection(manifest, protocol, flags):
    if "coverage_context" in flags:
        manifest["coverage_context_sha256"] = _digest("generation/coverage_context.py")
    if "behavioral_selection" in flags or protocol == "hardening":
        manifest["selection_sha256"] = _generation(
            "behavioral_selection.py", "training_edits.py", "edit_bindings.py", "edit_identity.py",
            "hardening.py", "review_probes.py", "selection.py", "final_selection.py")
    if "isolated_assertions" in flags:
        manifest["selection_sha256"].update(_generation("assertion_repair.py"))
    if "final_submission" in flags:
        manifest["final_submission_sha256"] = _generation("model.py", "request_policy.py", "refinement.py")
    if "hardening_v2" in flags:
        manifest["hardening_v2_sha256"] = _generation(
            "guard_edits.py", "saturated.py", "training_edits.py", "hardening.py", "refinement.py")
    if "contract_hardening" in flags:
        manifest["contract_hardening_sha256"] = _sources(
            "generation/behavior_judge.py", "generation/contract_review.py",
            "generation/contract_probe.py", "discrimination/outcomes.py")
    if "behavioral_rivals" in flags:
        manifest["behavioral_rivals_sha256"] = _sources(
            "generation/rival_inputs.py", "generation/rival_validation.py",
            "discrimination/outcomes.py", "sandbox.py")
    for flag, module in (("targeted_rivals", "gap_edits.py"), ("gap_assertions", "gap_assertions.py")):
        if flag in flags:
            manifest[flag + "_sha256"] = _digest("generation/" + module)


def implementation_manifest(protocol, flags, semantic_judge):
    manifest = {"pipeline_sha256": _sources(
        "agent.py", "benchmark.py", "config/arms.py", "config/dependencies.py", "config/writer.py",
        "config/strategies.py", "config/profiles/catalog.py", "config/profiles/resolve.py",
        "generation/candidates/selection.py", "generation/repair/repair_prompt.py",
        "models/writer_tools.py", "models/reasoning_effort.py", "models/request_evidence.py",
        "generation/pipeline/plan.py", "generation/pipeline/draft.py", "generation/pipeline/anchor.py",
        "generation/pipeline/submission.py", "generation/revision/refinement.py", "generation/revision/context.py",
        "generation/revision/review.py", "generation/revision/routing.py",
        "generation/prompts/catalog.py", "generation/prompts/provenance.py", "generation/prompts/rendering.py",
        "_layout.py", "artifacts.py",
    )}
    if {"scenario_extension", "preserve_on_gain"}.intersection(flags):
        manifest["scenario_extension_sha256"] = _digest("generation/scenario.py")
    if "phased_draft" in flags:
        _handoff(manifest, flags)
    if "traced_setup" in flags:
        manifest["traced_setup_sha256"] = _sources(
            "generation/trace_context.py", "generation/writer_context.py", "worker/trace_access.py",
            "generation/trace_selection.py", "generation/access_context.py", "panels.py", "sandbox.py")
    if "paired_refinement" in flags:
        manifest["refinement_trial_sha256"] = _generation(
            "refinement_trial.py", "refinement.py", "selection.py", "prompts/rendering.py")
    if semantic_judge:
        manifest["review_protocol_sha256"] = _sources(
            "semantic_judge.py", "review.py", "review_checkpoint.py", "review_calibration.py",
            "research/freeze.py", "research/review/ballots.py", "research/review/excerpts.py",
            "research/review/judge_responses.py", "research/review/scoring.py", "experiment/semantic.py")
    _repair(manifest, flags)
    _selection(manifest, protocol, flags)
    return manifest
