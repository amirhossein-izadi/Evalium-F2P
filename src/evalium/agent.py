"""Public entry points for single and paired regression test generation."""
import json
from contextlib import closing
from pathlib import Path

from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.llm.exceptions import LLMServiceUnavailableError, LLMTimeoutError

from .artifacts import write_json
from .generation.context.access_context import DraftAccess
from .generation.revision.behavior_judge import judge_guidance
from .models.model import BudgetedLLM
from .generation.pipeline.draft import build_shared_draft
from .generation.pipeline.plan import prepare_plan
from .generation.prompts import PromptProfile, draft_usage_guidance, prompt_manifest, render
from .generation.revision.refinement import RefinementSettings, refine_arm
from .generation.pipeline.runtime import create_conversation, run_turn, source_context
from .generation.candidates.saturation import INTERVENTION, record_skip, saturated
from .generation.candidates.selection import branch_feedback, coverage_feedback, head_coverage, select_candidate
from .generation.tools.source import ReadSource, SourceReader
from .generation.tools.submission import CandidateReviewer, SubmitTest
from .models.usage import save_usage
from .repository.patch_coordinates import source_patch
from .models.provider import ITERATIONS_PER_TURN, Provider
from .execution.sandbox import Sandbox

__all__ = [
    "BudgetedLLM", "CandidateReviewer", "ReadSource", "SourceReader", "SubmitTest",
    "branch_feedback", "coverage_feedback", "create_conversation", "generate", "generate_pair",
    "head_coverage", "propose_draft", "run_turn", "save_usage", "select_candidate", "source_context",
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
    with closing(create_conversation(
        sandbox, provider, output, reviewer, base_examples=base_examples,
        evidence_router=evidence_router, prompt_profile=prompt_profile,
    )) as conversation:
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
    plan = prepare_plan(
        flags=writer_interventions, protocol=refinement_protocol, access=draft_access_context,
        dispatch_limit=dispatch_limit, draft_limit=draft_dispatch_limit, direct=direct_draft,
        base_examples=base_examples, arms=arms, judge_provider=judge_provider, calibration_draft=calibration_draft,
    )
    draft_dir = output / "draft"
    draft_dir.mkdir()
    settings = RefinementSettings(
        protocol=plan.protocol, contrast_mode=contrast_mode, dispatch_limit=dispatch_limit,
        no_provider_reasoning=no_provider_reasoning, judge_provider=judge_provider,
        feedback_policy=feedback_policy, grounded_tools=plan.grounded, adaptive_writer=plan.adaptive,
        check_test="check_test" in plan.flags, api_diagnostics="api_change_diagnostics" in plan.flags,
        focused_context="focused_refinement" in plan.flags, prompt_profile=prompt_profile,
    )
    initial = CandidateReviewer(
        sandbox, draft_dir, guided=False, feedback_policy=feedback_policy, grounded_tools=plan.grounded,
        adaptive_writer=plan.adaptive, api_diagnostics=settings.api_diagnostics,
    )
    initial.public_only = "public_surface" in plan.flags
    initial.limit = 1
    manifest = prompt_manifest(prompt_profile, plan.protocol, "judge" in arms,
                               draft_access_context=plan.access, writer_interventions=plan.flags)
    with closing(create_conversation(
        sandbox, provider, draft_dir, initial, base_examples=base_examples, evidence_router=evidence_router,
        prompt_profile=prompt_profile, study_manifest=manifest, grounded_tools=plan.grounded,
        class_summaries=plan.adaptive, check_test=settings.check_test,
        iterations_per_turn=max(ITERATIONS_PER_TURN, dispatch_limit, plan.limit if plan.direct else 0),
    )) as source:
        shared = build_shared_draft(
            source, initial, provider, plan, manifest, calibration=calibration_draft, propose=propose_draft,
            preflight_head=preflight_head, evidence_router=evidence_router, no_provider_reasoning=no_provider_reasoning,
        )
        if shared is None:
            return {}
        # Only strict legacy selection makes a fully covered draft unbeatable.
        if (plan.flags == (INTERVENTION,) and plan.protocol == "legacy"
                and list(arms) == ["baseline", "guided"] and saturated(shared.candidate)):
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
            # Never turn a missing ledger or unaccounted request into a normal missing candidate.
            usage = json.loads((stage / "usage.json").read_bytes())
            write_json(stage / "arm-error.json", {"arm": arm, "status": status,
                                                  "dispatch_count": usage["dispatch_count"]})
            histories[arm] = None
    return histories
