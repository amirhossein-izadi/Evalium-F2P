"""Versioned prompt assets for the generator and its paired interventions."""

import json
import tomllib
from functools import cache
from hashlib import sha256
from importlib.resources import files
from string import Template
from typing import Literal

PromptProfile = Literal["core", "testing"]
DRAFT_ACCESS_ASSETS = {
    True: "draft_access.md",
    "routes": "draft_access_routes.md",
    "observables": "draft_access_experimental.md",
    "dynamic": "draft_access_dynamic.md",
    "grounded": "draft_access_grounded.md",
    "grounded_v3": "draft_access_grounded.md",
}


@cache
def _assets(name: str) -> bytes:
    return files(__package__).joinpath(name).read_bytes()


@cache
def _templates() -> dict[str, Template]:
    messages = tomllib.loads(_assets("messages.toml").decode())
    return {key: Template(value) for key, value in messages.items()}


def render(name: str, **values: object) -> str:
    return _templates()[name].substitute(values)


def handoff_message(name, **values):
    return Template(tomllib.loads(_assets("handoff.toml").decode())[name]).substitute(values)


def writer_policy_guidance(manifest):
    assets = (manifest or {}).get("asset_sha256", {})
    return [_assets(name).decode().strip() for name in ("single_submission.md", "public_surface.md")
            if name in assets]


def exploration_guidance(calls):
    return Template(_assets("explore_draft.md").decode().strip()).substitute(calls=calls)


def testing_guidance() -> str:
    return _assets("testing.md").decode().strip()


def draft_route_guidance(*, contracts=False) -> str:
    text = _assets("draft_route.md").decode().strip()
    if contracts:
        text += "\n" + _assets("api_contracts.md").decode().strip()
    return text


def failure_repair_guidance(evidence, *, mechanical=False):
    guide = tomllib.loads(_assets("failure_repair.toml").decode())
    hint = guide[evidence["kind"]]
    if evidence.get("missing"):
        hint = f"Unresolved dependency {evidence['missing']!r}. {hint}"
    prefix = "The harness added import unittest before screening again.\n" if mechanical else ""
    return f"{prefix}{shared_repair_guidance()}\n{hint}"


def shared_repair_guidance() -> str:
    return _assets("shared_repair.md").decode().strip()


def scenario_extension_guidance():
    return _assets("scenario_extension.md").decode().strip()


def final_submission_guidance(remaining: int) -> str:
    return Template(_assets("final_submission.md").decode().strip()).substitute(remaining=remaining)


def deduplication_guidance():
    return _assets("deduplicate_submissions.md").decode().strip()


def reference_repair_guidance():
    return _assets("repair_reference.md").decode().strip()


def hardening_v2_guidance():
    return _assets("hardening_v2.md").decode().strip()


def isolated_guidance() -> str:
    return _assets("isolated_assertions.md").decode().strip()


def hardening_guidance() -> str:
    return _assets("hardening.md").decode().strip()


def writer_triage_guidance(kind: str) -> str:
    return _writer_triage()[kind]


@cache
def _writer_triage() -> dict[str, str]:
    return tomllib.loads(_assets("writer_triage.toml").decode())


def secondary_scenario_guidance() -> str:
    return _assets("writer_secondary_scenario.md").decode().strip()


def draft_usage_guidance(evidence: dict) -> str:
    access = evidence.get("access")
    asset = "draft_usage.md"
    if access is not None:
        asset = DRAFT_ACCESS_ASSETS[access.get("mode", True)]
    return _assets(asset).decode().strip() + "\n" + json.dumps(evidence, ensure_ascii=False)


@cache
def writer_tool_digest() -> str:
    """Pin the tool registry, conditional registration and implementation sources."""
    generation = files("evalium.generation")
    resources = {
        "access_context.py": generation.joinpath("access_context.py"),
        "runtime.py": generation.joinpath("runtime.py"),
        "request_policy.py": generation.joinpath("request_policy.py"),
        "issue_text.py": files("evalium.environments").joinpath("issue_text.py"),
    }
    resources.update({f"tools/{tool.name}": tool for tool in generation.joinpath("tools").iterdir()
                      if tool.is_file() and tool.name.endswith(".py")})
    digest = sha256()
    for name, resource in sorted(resources.items()):
        digest.update(name.encode() + b"\0" + sha256(resource.read_bytes()).digest())
    return digest.hexdigest()


def prompt_manifest(profile: PromptProfile, refinement_protocol="legacy", judge=False, *,
                    draft_access_context=False, writer_interventions=(), semantic_judge=False, forecast=False) -> dict:
    if profile not in {"core", "testing"}:
        raise ValueError(f"Unknown prompt profile: {profile}")
    names = ["messages.toml", "testing.md"] if profile == "testing" else ["messages.toml"]
    if "phased_draft" in writer_interventions:
        names.append("handoff.toml")
    if draft_access_context:
        names.append(DRAFT_ACCESS_ASSETS[draft_access_context])
    elif refinement_protocol == "historical":
        names.append("draft_usage.md")
    if draft_access_context == "grounded_v3":
        names.extend(["writer_secondary_scenario.md", "writer_triage.toml"])
    if {"paired_focus", "focused_refinement"}.intersection(writer_interventions):
        names.append("focused_refinement.md")
    if "paired_refinement" in writer_interventions:
        names.append("strengthen_assertions.md")
    if "scenario_extension" in writer_interventions:
        names.append("scenario_extension.md")
    if "isolated_assertions" in writer_interventions:
        names.append("isolated_assertions.md")
    if "final_submission" in writer_interventions:
        names.append("final_submission.md")
    if "hardening_v2" in writer_interventions:
        names.append("hardening_v2.md")
    if "contract_hardening" in writer_interventions:
        names.extend(["contract_challenge.md", "verified_gap.md"])
        if "compact_review" in writer_interventions:
            names.append("compact_challenge.md")
    if "adaptive_hardening" in writer_interventions:
        names.append("repair_reference.md")
    if "deduplicate_submissions" in writer_interventions:
        names.append("deduplicate_submissions.md")
    if "draft_quality" in writer_interventions:
        names.append("draft_route.md")
    if "failure_repair" in writer_interventions:
        names.append("failure_repair.toml")
    if "iterative_repair" in writer_interventions:
        names.append("iterative_repair.toml")
    if "observable_repair" in writer_interventions:
        names.append("observable_repair.toml")
    if "joint_repair" in writer_interventions:
        names.append("joint_repair.toml")
    if "adaptive_joint_repair" in writer_interventions:
        names.append("adaptive_joint.toml")
    if "branch_repair" in writer_interventions:
        names.append("branch_repair.toml")
    if "retain_trigger" in writer_interventions:
        names.append("retain_trigger.md")
    if "explore_draft" in writer_interventions:
        names.append("explore_draft.md")
    if "progress_repair" in writer_interventions:
        names.append("repair_progress.toml")
    for policy in ("single_submission", "public_surface"):
        if policy in writer_interventions:
            names.append(policy + ".md")
    if "api_contracts" in writer_interventions:
        names.append("api_contracts.md")
    if "check_test" in writer_interventions:
        names.append("check_test.md")
    if "coverage_context" in writer_interventions:
        names.append("coverage_context.md")
    if forecast:
        names.append("survival_forecast.md")
    if semantic_judge:
        names.extend(["semantic_judge.md", "scenario_checklist.md"])
    if refinement_protocol == "repair_probe" or "failure_repair" in writer_interventions:
        names.append("shared_repair.md")
    if refinement_protocol != "legacy":
        names.append("judge_protocol.toml")
        if judge:
            if refinement_protocol == "historical":
                names.append("bug_patterns.toml")
            if refinement_protocol == "hardening":
                names.extend(["contract_review.md", "contract_feedback.md", "hardening.md"])
            elif refinement_protocol in {"historical", "contract"}:
                names.extend(["contract_review.md", "contract_feedback.md"])
            else:
                names.append("executable_review.md" if refinement_protocol in {"probe", "repair_probe"} else "behavior_judge.md")
    manifest = {
        "profile": profile,
        "asset_sha256": {name: sha256(_assets(name)).hexdigest() for name in names},
        "writer_tool_sha256": writer_tool_digest(),
    }
    if {"scenario_extension", "preserve_on_gain"}.intersection(writer_interventions):
        module = files("evalium.generation").joinpath("scenario.py")
        manifest["scenario_extension_sha256"] = sha256(module.read_bytes()).hexdigest()
    if "phased_draft" in writer_interventions:
        manifest["phase_only"] = "phase_only" in writer_interventions
        for option in ("post_plan_lookup", "reserve_plan_lookup", "negative_contract"):
            if option in writer_interventions:
                manifest[option] = True
        manifest["open_writing"] = "open_writing" in writer_interventions
        manifest["counterexample_plan"] = "counterexample_plan" in writer_interventions
        from ..interventions import stable_catalog

        manifest["stable_tools"] = stable_catalog(writer_interventions)
        manifest["adaptive_counterexample"] = "adaptive_counterexample" in writer_interventions
        manifest["branch_counterexample"] = "branch_counterexample" in writer_interventions
        manifest["stable_repair"] = "stable_repair" in writer_interventions
        manifest["distinguishing_input"] = "distinguishing_input" in writer_interventions
        manifest["handoff_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/handoff.py", "generation/model.py", "generation/runtime.py",
                         "generation/counterexamples.py", "generation/interventions.py", "agent.py")
        }
        if manifest["stable_repair"]:
            for name in ("generation/draft_quality.py", "generation/repair_loop.py"):
                manifest["handoff_sha256"][name] = sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
        for policy in ("oracle_design", "input_partition", "oracle_selection", "primary_case_first", "contract_pair"):
            if policy in writer_interventions:
                manifest[policy] = True
        if "scoped_oracle" in writer_interventions:
            manifest["scoped_oracle"] = True
            name = "generation/oracle_scope.py"
            manifest["handoff_sha256"][name] = sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
        if "contrast_assertions" in writer_interventions:
            manifest["contrast_assertions"] = True
            name = "generation/contrast_inputs.py"
            manifest["handoff_sha256"][name] = sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
        if manifest["branch_counterexample"] or manifest["distinguishing_input"] or manifest.get("contrast_assertions"):
            for name in ("generation/output_routes.py", "sandbox.py", "patch_coordinates.py"):
                manifest["handoff_sha256"][name] = sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
    if "traced_setup" in writer_interventions:
        manifest["traced_setup_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/trace_context.py", "generation/writer_context.py", "worker/trace_access.py",
                         "generation/trace_selection.py", "generation/access_context.py", "panels.py", "sandbox.py")
        }
    if "paired_refinement" in writer_interventions:
        manifest["refinement_trial_sha256"] = {
            name: sha256(files("evalium.generation").joinpath(name).read_bytes()).hexdigest()
            for name in ("refinement_trial.py", "refinement.py", "selection.py", "prompts/rendering.py")
        }
    if semantic_judge:
        manifest["review_protocol_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("semantic_judge.py", "review.py", "review_checkpoint.py",
                         "review_calibration.py", "experiment/semantic.py")
        }
    if "failure_repair" in writer_interventions:
        manifest["failure_repair_sha256"] = {
            name: sha256(files("evalium.generation").joinpath(name).read_bytes()).hexdigest()
            for name in ("failure_repair.py", "prompts/rendering.py")
        }
    if "iterative_repair" in writer_interventions:
        manifest["repair_loop_sha256"] = sha256(files("evalium.generation").joinpath("repair_loop.py").read_bytes()).hexdigest()
    if "progress_repair" in writer_interventions:
        module = files("evalium.generation").joinpath("repair_progress.py")
        manifest["repair_progress_sha256"] = sha256(module.read_bytes()).hexdigest()
        contract = files("evalium.generation").joinpath("path_contract.py")
        manifest["path_contract_sha256"] = sha256(contract.read_bytes()).hexdigest()
        checks = files("evalium.generation").joinpath("observable_repair.py")
        manifest["repair_assertion_sites_sha256"] = sha256(checks.read_bytes()).hexdigest()
        setup = files("evalium.generation").joinpath("setup_import.py")
        manifest["setup_import_sha256"] = sha256(setup.read_bytes()).hexdigest()
    if "observable_repair" in writer_interventions:
        module = files("evalium.generation").joinpath("observable_repair.py")
        manifest["observable_repair_sha256"] = sha256(module.read_bytes()).hexdigest()
    if "joint_repair" in writer_interventions:
        module = files("evalium.generation").joinpath("joint_repair.py")
        manifest["joint_repair_sha256"] = sha256(module.read_bytes()).hexdigest()
    if "adaptive_joint_repair" in writer_interventions:
        module = files("evalium.generation").joinpath("adaptive_joint.py")
        manifest["adaptive_joint_repair_sha256"] = sha256(module.read_bytes()).hexdigest()
    if "branch_repair" in writer_interventions:
        module = files("evalium.generation").joinpath("branch_repair.py")
        manifest["branch_repair_sha256"] = sha256(module.read_bytes()).hexdigest()
        contract = files("evalium.generation").joinpath("branch_contract.py")
        manifest["branch_contract_sha256"] = sha256(contract.read_bytes()).hexdigest()
    if "restore_teardown" in writer_interventions:
        module = files("evalium.generation").joinpath("teardown.py")
        manifest["restore_teardown_sha256"] = sha256(module.read_bytes()).hexdigest()
    if "setup_probe" in writer_interventions:
        manifest["setup_probe_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/tools/setup_probe.py", "generation/repair_loop.py",
                         "worker/setup_probe.py", "worker/observe.py", "worker/candidate.py")
        }
    if "prerequisite_checks" in writer_interventions:
        manifest["prerequisites_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/tools/prerequisites.py", "worker/observe.py", "worker/candidate.py")
        }
    if "public_surface" in writer_interventions:
        module = files("evalium.generation").joinpath("public_surface.py")
        manifest["public_surface_sha256"] = sha256(module.read_bytes()).hexdigest()
    if "api_contracts" in writer_interventions:
        manifest["api_contracts_sha256"] = sha256(files("evalium.generation").joinpath("api_contracts.py").read_bytes()).hexdigest()
    if "explore_draft" in writer_interventions:
        manifest["draft_exploration_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("agent.py", "generation/model.py")
        }
    if "recover_submissions" in writer_interventions:
        manifest["submission_recovery_sha256"] = {
            name: sha256(files("evalium.generation").joinpath(name).read_bytes()).hexdigest()
            for name in ("model.py", "reasoning_history.py", "submission_recovery.py", "usage.py")
        }
        manifest["submission_recovery_sha256"]["assertion_profile.py"] = sha256(
            files("evalium").joinpath("assertion_profile.py").read_bytes()
        ).hexdigest()
    if "draft_quality" in writer_interventions:
        manifest["draft_quality_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/draft_quality.py", "generation/refinement.py", "generation/access_routes.py",
                         "worker/coverage_metrics.py",
                         "failure_paths.py", "agent.py")
        }
    if "coverage_context" in writer_interventions:
        source = files("evalium.generation").joinpath("coverage_context.py").read_bytes()
        manifest["coverage_context_sha256"] = sha256(source).hexdigest()
    if "behavioral_selection" in writer_interventions or refinement_protocol == "hardening":
        manifest["selection_sha256"] = {
            name: sha256(files("evalium.generation").joinpath(name).read_bytes()).hexdigest()
            for name in ("behavioral_selection.py", "training_edits.py", "edit_bindings.py", "edit_identity.py", "hardening.py",
                         "review_probes.py", "selection.py", "final_selection.py")
        }
    if "isolated_assertions" in writer_interventions:
        code = files("evalium.generation").joinpath("assertion_repair.py").read_bytes()
        manifest["selection_sha256"]["assertion_repair.py"] = sha256(code).hexdigest()
    if "final_submission" in writer_interventions:
        manifest["final_submission_sha256"] = {
            name: sha256(files("evalium.generation").joinpath(name).read_bytes()).hexdigest()
            for name in ("model.py", "request_policy.py", "refinement.py")
        }
    if "hardening_v2" in writer_interventions:
        manifest["hardening_v2_sha256"] = {
            name: sha256(files("evalium.generation").joinpath(name).read_bytes()).hexdigest()
            for name in ("guard_edits.py", "saturated.py", "training_edits.py", "hardening.py", "refinement.py")
        }
    if "contract_hardening" in writer_interventions:
        manifest["contract_hardening_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/behavior_judge.py", "generation/contract_review.py",
                         "generation/contract_probe.py", "discrimination/outcomes.py")
        }
    if "behavioral_rivals" in writer_interventions:
        manifest["behavioral_rivals_sha256"] = {
            name: sha256(files("evalium").joinpath(name).read_bytes()).hexdigest()
            for name in ("generation/rival_inputs.py", "generation/rival_validation.py",
                         "discrimination/outcomes.py", "sandbox.py")
        }
    for flag, module in (("targeted_rivals", "gap_edits.py"), ("gap_assertions", "gap_assertions.py")):
        if flag in writer_interventions:
            manifest[flag + "_sha256"] = sha256(files("evalium.generation").joinpath(module).read_bytes()).hexdigest()
    return manifest


def focused_refinement_context(**values):
    return Template(_assets("focused_refinement.md").decode()).substitute(values)


def check_test_guidance():
    return _assets("check_test.md").decode().strip()


def annotated_coverage_guidance(excerpt):
    return Template(_assets("coverage_context.md").decode()).substitute(excerpt=excerpt).strip()


def assertion_guidance():
    return _assets("strengthen_assertions.md").decode().strip()


def refinement(arm: str, lines, arcs, predicates, examples) -> str:
    parts = [render("revision")]
    if arcs:
        parts.append(render("branch_feedback", points=json.dumps(arcs)))
    if lines:
        parts.append(render("line_feedback", points=json.dumps(lines)))
    if arm == "contrast":
        parts.append(render("contrast", predicates=json.dumps(predicates)))
        if examples:
            parts.append(render("disagreement", examples=json.dumps(examples)))
    return "\n".join(parts)
