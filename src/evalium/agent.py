"""Generate and refine PR regression tests using OpenHands conversations."""

import json
from contextlib import closing
from pathlib import Path

from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.llm.exceptions import LLMServiceUnavailableError, LLMTimeoutError

from .artifacts import write_json
from .case import sha
from .generation.access_context import GROUNDED_WRITER_MODES, DraftAccess
from .generation.behavior_judge import judge_guidance
from .generation.model import BudgetedLLM
from .generation.prompts import (
    PromptProfile,
    draft_usage_guidance,
    prompt_manifest,
    render,
)
from .generation.refinement import RefinementSettings, SharedDraft, refine_arm
from .generation.runtime import create_conversation, run_turn, source_context
from .generation.saturation import INTERVENTION, record_skip, saturated
from .generation.selection import (
    branch_feedback,
    coverage_feedback,
    coverage_targets,
    head_coverage,
    select_candidate,
)
from .generation.tools.source import ReadSource, SourceReader
from .generation.tools.submission import CandidateReviewer, SubmitTest
from .generation.usage import save_usage
from .observability import span
from .patch_coordinates import source_patch
from .provider import ITERATIONS_PER_TURN, TURNS, Provider
from .sandbox import Sandbox

# Retain the published imports while the implementations live in generation/.
__all__ = [
    "BudgetedLLM",
    "CandidateReviewer",
    "ReadSource",
    "SourceReader",
    "SubmitTest",
    "branch_feedback",
    "coverage_feedback",
    "create_conversation",
    "generate",
    "generate_pair",
    "head_coverage",
    "propose_draft",
    "run_turn",
    "save_usage",
    "select_candidate",
    "source_context",
]


def propose_draft(conversation, sandbox, reviewer, *, direct=False, usage_context=None, lookup_calls=None):
    from .generation.prompts.rendering import exploration_guidance

    conversation.send_message(
        render("draft", issue=sandbox.case.instance.issue, patch=source_patch(sandbox.case))
        + ("\n" + draft_usage_guidance(usage_context) if usage_context is not None else "")
        + ("\n" + exploration_guidance(lookup_calls) if lookup_calls else "")
        + ("\n" + judge_guidance()["draft_submission"] if direct else "")
    )
    if not run_turn(conversation):
        return False
    if not reviewer.attempts:
        conversation.send_message(render("resubmit"))
        run_turn(conversation)
        return False
    return True


def generate(
    sandbox: Sandbox,
    provider: Provider,
    output: Path,
    guided: bool,
    *,
    base_examples=True,
    evidence_router=None,
    prompt_profile: PromptProfile = "testing",
):
    reviewer = CandidateReviewer(sandbox, output, guided)
    with closing(
        create_conversation(
            sandbox,
            provider,
            output,
            reviewer,
            base_examples=base_examples,
            evidence_router=evidence_router,
            prompt_profile=prompt_profile,
        )
    ) as conversation:
        try:
            has_revision_budget = propose_draft(conversation, sandbox, reviewer)
            if has_revision_budget and len(reviewer.attempts) == 1:
                conversation.send_message(render("revision"))
                run_turn(conversation)
        finally:
            save_usage(conversation, provider, output)
    return reviewer.attempts


def generate_pair(
    sandbox: Sandbox,
    provider: Provider,
    output: Path,
    arms=("baseline", "guided"),
    contrast_mode="condition",
    *,
    base_examples=True,
    evidence_router=None,
    prompt_profile: PromptProfile = "testing",
    dispatch_limit: int = ITERATIONS_PER_TURN,
    draft_dispatch_limit: int | None = None,
    direct_draft: bool = False,
    no_provider_reasoning: bool = False,
    judge_provider: Provider | None = None,
    calibration_draft: SubmitTest | None = None,
    preflight_head: dict | None = None,
    refinement_protocol: str = "legacy",
    draft_access_context: DraftAccess = False,
    feedback_policy: str | None = None,
    writer_interventions=(),
):
    """Fork a single observed draft into the requested refinement conditions."""
    if dispatch_limit < 2:
        raise ValueError("Shared per-stage dispatch limit must be at least 2")
    if draft_dispatch_limit is None:
        # The draft has two SDK turns (explore, then a forced resubmit). Sharing one
        # turn's dispatch budget across both lets exploration starve submission.
        draft_dispatch_limit = TURNS * ITERATIONS_PER_TURN
    from .generation.interventions import validate_draft_policy, validate_hardening
    from .generation.refinement_trial import validate_trial

    validate_draft_policy(writer_interventions, draft_access_context, draft_dispatch_limit)
    validate_trial(writer_interventions, refinement_protocol, arms)
    validate_hardening(writer_interventions)
    standalone = "writer_hardening" in writer_interventions
    if standalone and ("judge" in arms or judge_provider is not None):
        raise ValueError("No reviewer allowed for writer_hardening")
    if ("hardening_control" in arms) != (standalone or "paired_hardening" in writer_interventions):
        raise ValueError("paired_hardening requires the hardening_control arm")
    if "contract_hardening" in writer_interventions and "adaptive_hardening" not in writer_interventions:
        raise ValueError("contract_hardening requires adaptive_hardening")
    if "adaptive_hardening" in writer_interventions and (
            refinement_protocol != "hardening" or "hardening_v2" not in writer_interventions or not (standalone or "judge" in arms)):
        raise ValueError("adaptive_hardening requires a hardening_v2 judge")
    shared_repair = refinement_protocol == "repair_probe"
    if "explore_draft" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("explore_draft requires iterative_repair")
    if "native_single_call" in writer_interventions and "single_submission" not in writer_interventions:
        raise ValueError("native_single_call requires single_submission")
    if "single_submission" in writer_interventions and "recover_submissions" not in writer_interventions:
        raise ValueError("single_submission requires recover_submissions")
    quality = "draft_quality" in writer_interventions
    if "retain_trigger" in writer_interventions and "progress_repair" not in writer_interventions:
        raise ValueError("retain_trigger requires progress_repair")
    if "restore_teardown" in writer_interventions and "progress_repair" not in writer_interventions:
        raise ValueError("restore_teardown requires progress_repair")
    if "progress_repair" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("progress_repair requires iterative_repair")
    if "prerequisite_checks" in writer_interventions and "iterative_repair" not in writer_interventions:
        raise ValueError("prerequisite_checks requires iterative_repair")
    if "iterative_repair" in writer_interventions and "failure_repair" not in writer_interventions:
        raise ValueError("iterative_repair requires failure_repair")
    if "failure_repair" in writer_interventions and "draft_quality" not in writer_interventions:
        raise ValueError("failure_repair requires draft_quality")
    if "api_contracts" in writer_interventions and not quality:
        raise ValueError("api_contracts requires draft_quality")
    if quality and (shared_repair or not direct_draft or calibration_draft is not None):
        raise ValueError("draft_quality requires a fresh direct draft without a second repair policy")
    if shared_repair and draft_dispatch_limit < 2:
        raise ValueError("Shared probe repair needs one draft dispatch and one repair dispatch")
    explore = "explore_draft" in writer_interventions
    if explore and draft_dispatch_limit < 3:
        raise ValueError("explore_draft requires at least three draft calls")
    if draft_dispatch_limit < 1:
        raise ValueError("Draft dispatch limit must be positive")
    draft_dir = output / "draft"
    draft_dir.mkdir()
    grounded_tools = draft_access_context in GROUNDED_WRITER_MODES
    adaptive_writer = draft_access_context == "grounded_v3"
    api_diagnostics = "api_change_diagnostics" in writer_interventions
    initial = CandidateReviewer(sandbox, draft_dir, guided=False, feedback_policy=feedback_policy,
                                grounded_tools=grounded_tools, adaptive_writer=adaptive_writer,
                                api_diagnostics=api_diagnostics)
    initial.public_only = "public_surface" in writer_interventions
    initial.limit = 1
    check_test = "check_test" in writer_interventions
    histories = {}
    manifest = prompt_manifest(prompt_profile, refinement_protocol, "judge" in arms,
                               draft_access_context=draft_access_context, writer_interventions=writer_interventions)
    with closing(
        create_conversation(
            sandbox,
            provider,
            draft_dir,
            initial,
            base_examples=base_examples,
            evidence_router=evidence_router,
            prompt_profile=prompt_profile,
            study_manifest=manifest,
            grounded_tools=grounded_tools,
            class_summaries=adaptive_writer,
            check_test=check_test,
            iterations_per_turn=max(ITERATIONS_PER_TURN, dispatch_limit, draft_dispatch_limit if direct_draft else 0),
        )
    ) as source:
        source.agent.llm.evalium_native_single_call = "native_single_call" in writer_interventions
        source.agent.llm.evalium_single_submission = "single_submission" in writer_interventions
        source.agent.llm.evalium_recover_submissions = "recover_submissions" in writer_interventions
        source.agent.llm._no_provider_reasoning = no_provider_reasoning
        source.agent.llm._call_limit = draft_dispatch_limit - int(shared_repair)
        quality_digest = None
        shared_repair_digest = None
        draft_usage_digest = None
        try:
            with span("agent.draft", arm="draft"):
                source.agent.llm._submit_only = direct_draft and not explore
                if explore:
                    # One call for submission and at least one remaining repair if needed.
                    source.agent.llm._draft_lookup_calls = draft_dispatch_limit - 2
                try:
                    if calibration_draft is None:
                        draft_options = {}
                        if base_examples and (draft_access_context or refinement_protocol == "historical"):
                            from .generation.writer_context import draft_context
                            usage = draft_context(sandbox.case.base, sandbox.case.instance.issue,
                                                  source_patch(sandbox.case), sandbox.changed,
                                                  head=sandbox.case.head if draft_access_context else None,
                                                  access_mode=draft_access_context,
                                                  sandbox=sandbox,
                                                  traced_setup="traced_setup" in writer_interventions)
                            payload = (json.dumps(usage, indent=2, ensure_ascii=False) + "\n").encode()
                            (draft_dir / "base-usage.json").write_bytes(payload)
                            draft_usage_digest = sha(payload)
                            draft_options["usage_context"] = usage
                        if explore:
                            draft_options["lookup_calls"] = draft_dispatch_limit - 2
                        if "phased_draft" in writer_interventions:
                            from .generation.handoff import investigate

                            source.agent.llm._submit_only = False
                            source.agent.llm._stable_tools = manifest["stable_tools"]
                            investigate(source, sandbox, draft_options.get("usage_context"), draft_dir, writer_interventions)
                        else:
                            propose_draft(source, sandbox, initial, direct=direct_draft and not explore, **draft_options)
                    else:
                        source.send_message(render("draft", issue=sandbox.case.instance.issue, patch=source_patch(sandbox.case))
                                            + "\nFixed calibration draft:\n" + calibration_draft.source)
                        initial(calibration_draft)

                finally:
                    # Keep the declaration across repair. _retry_once still
                    # restricts execution to submit_test. Never undo a fallback.
                    if "stable_repair" not in writer_interventions:
                        source.agent.llm._stable_tools = False
                    source.agent.llm._submit_only = False
                    source.agent.llm._draft_lookup_calls = None
            if quality and initial.attempts:
                from .generation.draft_quality import improve_draft
                draft, quality_digest = improve_draft(
                    source, initial, api_contracts="api_contracts" in writer_interventions,
                    failure_repair="failure_repair" in writer_interventions,
                    iterative="iterative_repair" in writer_interventions,
                    retain_trigger="retain_trigger" in writer_interventions,
                    scoped_oracle="scoped_oracle" in writer_interventions,
                    joint_repair="joint_repair" in writer_interventions,
                    adaptive_joint_repair="adaptive_joint_repair" in writer_interventions,
                    branch_repair="branch_repair" in writer_interventions,
                    observable_repair="observable_repair" in writer_interventions,
                    progress="progress_repair" in writer_interventions,
                    teardown="restore_teardown" in writer_interventions,
                    prerequisites="prerequisite_checks" in writer_interventions,
                    setup_probe="setup_probe" in writer_interventions,
                )
            if shared_repair:
                from .generation.shared_repair import repair_before_fork
                source.agent.llm._call_limit = draft_dispatch_limit
                shared_repair_digest = repair_before_fork(source, initial, draft_dispatch_limit)
        finally:
            source.agent.llm._stable_tools = False
            save_usage(source, provider, draft_dir)
        if not initial.attempts:
            return histories
        if not quality:
            draft = initial.attempts[-1]
        targets = coverage_targets(draft, preflight_head)
        files = (draft_dir / draft["artifact"]).read_bytes()
        repair = None
        challenges = []
        if refinement_protocol == "historical":
            from .generation.contract_review import historical_challenges
            from .generation.writer_context import repair_context
            task = sandbox.case.instance
            repair = repair_context(sandbox.case.base, files.decode(), draft, retrieve=base_examples,
                                    changed_paths=sandbox.changed)
            challenges = historical_challenges(task.instance_id, task.issue, source_patch(sandbox.case))
        # A repaired shared anchor starts each fork as its first candidate.
        anchor_name = "candidate-1.py" if quality or (shared_repair and len(initial.attempts) == 2) else draft["artifact"]
        shared = SharedDraft(
            candidate=draft,
            anchor_name=anchor_name,
            source=files,
            targets=targets,
            provenance={
                **({"draft_quality_sha256": quality_digest} if quality else {}),
                **({"shared_repair_sha256": shared_repair_digest} if shared_repair else {}),
                "draft_conversation": source.id.hex,
                "draft_base_usage_sha256": draft_usage_digest,
                "base_examples": base_examples,
                "evidence_router": evidence_router,
                **({"feedback_policy": feedback_policy} if feedback_policy else {}),
                "prompts": manifest,
                **({"writer_interventions": list(writer_interventions)} if writer_interventions else {}),
            },
            repair=repair,
            challenges=challenges,
        )
        settings = RefinementSettings(
            protocol=refinement_protocol,
            contrast_mode=contrast_mode,
            dispatch_limit=dispatch_limit,
            no_provider_reasoning=no_provider_reasoning,
            judge_provider=judge_provider,
            feedback_policy=feedback_policy,
            grounded_tools=grounded_tools,
            adaptive_writer=adaptive_writer,
            check_test=check_test,
            api_diagnostics=api_diagnostics,
            focused_context="focused_refinement" in writer_interventions,
            prompt_profile=prompt_profile,
        )
        # Only legacy baseline/guided require a strict gain. Preserve all other policies.
        if (list(writer_interventions) == [INTERVENTION] and refinement_protocol == "legacy"
                and list(arms) == ["baseline", "guided"] and saturated(draft)):
            return {arm: record_skip(output / arm, shared, provider.model) for arm in arms}
        return _refine_independently(arms, source, sandbox, provider, output, shared, settings)


def _refine_independently(arms, source, sandbox, provider, output, shared, settings):
    """Account for failed provider requests once and continue independent siblings."""
    histories = {}
    for arm in arms:
        stage = output / arm
        try:
            histories[arm] = refine_arm(source, sandbox, provider, stage, arm, shared, settings)
        except (LLMTimeoutError, LLMServiceUnavailableError, ConversationRunError) as exc:
            cause = exc.original_exception if isinstance(exc, ConversationRunError) else exc
            if isinstance(cause, LLMTimeoutError):
                status = "model_timeout"
            elif isinstance(cause, LLMServiceUnavailableError):
                status = "provider_unavailable"
            else:
                raise
            # A fork must have closed its usage ledger. Never turn a write failure
            # or an unaccounted provider request into a normal missing candidate.
            usage = json.loads((stage / "usage.json").read_bytes())
            write_json(stage / "arm-error.json", {"arm": arm, "status": status,
                                                  "dispatch_count": usage["dispatch_count"]})
            histories[arm] = None
    return histories
