"""Run one refinement fork and record exactly what its writer saw."""
import json
from contextlib import closing
from dataclasses import dataclass

from ...artifacts import sha, write_json
from ...observability import span
from ...models.provider import Provider
from ..pipeline.submission import configure_writer
from ..prompts.rendering import deduplication_guidance, final_submission_guidance
from .refinement_trial import continuation
from .context import open_branch, prepare_context
from .review import review_feedback as _review_feedback
from .routing import prepare_review
from ..pipeline.runtime import run_turn
from .scenario import screen_preservation
from ..tools.submission import CandidateReviewer
from ...models.usage import save_usage


@dataclass(frozen=True)
class RefinementSettings:
    protocol: str
    contrast_mode: str
    dispatch_limit: int
    no_provider_reasoning: bool
    judge_provider: Provider | None
    feedback_policy: str | None
    grounded_tools: bool = False
    adaptive_writer: bool = False
    check_test: bool = False
    api_diagnostics: bool = False
    focused_context: bool = False
    prompt_profile: str = "testing"

    @classmethod
    def for_plan(cls, plan, **options):
        return cls(protocol=plan.protocol, grounded_tools=plan.grounded, adaptive_writer=plan.adaptive,
                   check_test="check_test" in plan.flags, api_diagnostics="api_change_diagnostics" in plan.flags,
                   focused_context="focused_refinement" in plan.flags, **options)

    def draft_reviewer(self, sandbox, directory, flags):
        reviewer = CandidateReviewer(
            sandbox, directory, guided=False, feedback_policy=self.feedback_policy, grounded_tools=self.grounded_tools,
            adaptive_writer=self.adaptive_writer, api_diagnostics=self.api_diagnostics,
        )
        reviewer.public_only = "public_surface" in flags
        reviewer.limit = 1
        return reviewer


@dataclass(frozen=True)
class SharedDraft:
    candidate: dict
    anchor_name: str
    source: bytes
    targets: dict
    provenance: dict
    repair: dict | None
    challenges: list


def _seed_reviewer(sandbox, output, draft, settings):
    output.mkdir()
    reviewer = CandidateReviewer(sandbox, output, guided=False, feedback_policy=settings.feedback_policy,
                                 grounded_tools=settings.grounded_tools, adaptive_writer=settings.adaptive_writer,
                                 api_diagnostics=settings.api_diagnostics)
    interventions = draft.provenance.get("writer_interventions", ())
    reviewer.public_only = "public_surface" in interventions
    reviewer.deduplicate = "deduplicate_submissions" in interventions
    anchor = draft.candidate
    if draft.anchor_name != anchor["artifact"]:
        anchor = {**anchor, "artifact": draft.anchor_name}
    (output / draft.anchor_name).write_bytes(draft.source)
    reviewer.attempts.append(anchor)
    reviewer.save_screening()

    return reviewer


def _finish_prompt(branch, sandbox, provider, draft, arm, output, settings, reviewer, route, prompt):
    decision = route.decision
    hardening = route.hardening
    interventions = draft.provenance.get("writer_interventions", ())
    if arm in {"judge", "review"} and decision in {None, "review_gap"}:
        training = hardening if "contract_hardening" in interventions else None
        prompt += _review_feedback(branch, sandbox, provider, draft, arm, output, settings, training)
    if "final_submission" in interventions:
        writer = branch.agent.llm
        remaining = writer._call_limit - len(writer._dispatches)
        if remaining > 0:
            writer._final_submission = True
            prompt += "\n" + final_submission_guidance(remaining)
    if reviewer.deduplicate:
        prompt += "\n" + deduplication_guidance()
    return prompt


def _run_revision(branch, reviewer, route, protocol, interventions, output):
    decision = route.decision
    hardening = route.hardening
    prompt = protocol["revision_prompt"]
    if hardening is not None:
        hardening.review_sha = protocol["review_sha256"] if route.v2 else None
        if decision == "guided_fallback":
            hardening.run_guided(branch, reviewer, prompt)
        else:
            hardening.run(branch, reviewer, prompt, repair_reference=decision == "repair_reference")
    else:
        branch.send_message(prompt)
        completed = run_turn(branch)
        if "paired_refinement" in interventions:
            writer = branch.agent.llm
            step = continuation(
                protocol["arm"], reviewer.attempts, completed=completed, used=len(writer._dispatches),
                ceiling=writer._call_limit, final_submission="final_submission" in interventions,
            )
            protocol["continuation"] = step
            write_json(output / "protocol.json", protocol)
            if step["status"] == "requested":
                reviewer.limit = 3  # Anchor, first revision and one further submission.
                branch.send_message(step["prompt"])
                run_turn(branch)


def refine_arm(source, sandbox, provider, output, arm, draft, settings):
    reviewer = _seed_reviewer(sandbox, output, draft, settings)
    interventions = draft.provenance.get("writer_interventions", ())
    route = prepare_review(sandbox, output, arm, draft, reviewer.attempts[0], settings, provider)
    if route.skip:
        return reviewer.attempts
    context = prepare_context(sandbox, reviewer, draft, arm, settings, route.decision)
    branch, prompt = open_branch(source, sandbox, provider, output, reviewer, draft, settings, context)
    with closing(branch):
        configure_writer(branch.agent.llm, interventions, no_provider_reasoning=settings.no_provider_reasoning,
                         limit=settings.dispatch_limit)
        branch.agent._candidate_reviewer = reviewer
        try:
            prompt = _finish_prompt(branch, sandbox, provider, draft, arm, output, settings, reviewer, route, prompt)
            review_sha = sha((output / "behavior-review.json").read_bytes()) if route.v2 else None
            protocol = {
                **route.provenance(),
                **({"review_sha256": review_sha} if route.v2 else {}),
                "draft_sha256": draft.candidate["sha256"],
                **draft.provenance,
                "revision_conversation": branch.id.hex,
                **({"revision_context": "focused"} if context.focused else {}),
                **context.record(prompt),
            }
            (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
            with span("agent.refine", arm=arm):
                _run_revision(branch, reviewer, route, protocol, interventions, output)
        finally:
            save_usage(branch, provider, output)
    if "preserve_on_gain" in interventions:
        screen_preservation(reviewer)
    return reviewer.attempts
