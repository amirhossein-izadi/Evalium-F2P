"""Generate and refine PR regression tests using OpenHands conversations."""

import json
from contextlib import closing
from pathlib import Path

from .case import sha
from .contrast import changed_predicates, disagreement_examples
from .generation.behavior_judge import feedback as judge_feedback, judge_guidance, review_draft
from .generation.model import BudgetedLLM, save_model_usage, save_usage
from .generation.prompts import PromptProfile, draft_usage_guidance, prompt_manifest, refinement, render
from .generation.runtime import create_conversation, create_model, run_turn, source_context
from .generation.selection import (
    branch_feedback,
    coverage_feedback,
    coverage_targets,
    head_coverage,
    select_candidate,
)
from .generation.tools.source import ReadSource, SourceReader
from .generation.tools.submission import CandidateReviewer, SubmitTest
from .observability import span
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


def propose_draft(conversation, sandbox, reviewer, *, direct=False, usage_context=None):
    conversation.send_message(
        render("draft", issue=sandbox.case.instance.issue, patch=sandbox.case.patch)
        + ("\n" + draft_usage_guidance(usage_context) if usage_context is not None else "")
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
):
    """Fork a single observed draft into the requested refinement conditions."""
    if dispatch_limit < 2:
        raise ValueError("Shared per-stage dispatch limit must be at least 2")
    if draft_dispatch_limit is None:
        # The draft has two SDK turns (explore, then a forced resubmit). Sharing one
        # turn's dispatch budget across both lets exploration starve submission.
        draft_dispatch_limit = TURNS * ITERATIONS_PER_TURN
    shared_repair = refinement_protocol == "repair_probe"
    if shared_repair and draft_dispatch_limit < 2:
        raise ValueError("Shared probe repair needs one draft dispatch and one repair dispatch")
    if draft_dispatch_limit < 1:
        raise ValueError("Draft dispatch limit must be positive")
    draft_dir = output / "draft"
    draft_dir.mkdir()
    initial = CandidateReviewer(sandbox, draft_dir, guided=False)
    initial.limit = 1
    histories = {}
    manifest = prompt_manifest(prompt_profile, refinement_protocol, "judge" in arms)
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
            iterations_per_turn=max(ITERATIONS_PER_TURN, dispatch_limit, draft_dispatch_limit if direct_draft else 0),
        )
    ) as source:
        source.agent.llm._no_provider_reasoning = no_provider_reasoning
        source.agent.llm._call_limit = draft_dispatch_limit - int(shared_repair)
        shared_repair_digest = None
        draft_usage_digest = None
        try:
            with span("agent.draft", arm="draft"):
                source.agent.llm._submit_only = direct_draft
                try:
                    if calibration_draft is None:
                        draft_options = {}
                        if refinement_protocol == "historical" and base_examples:
                            from .generation.writer_context import draft_context
                            usage = draft_context(sandbox.case.base, sandbox.case.instance.issue,
                                                  sandbox.case.patch, sandbox.changed)
                            payload = (json.dumps(usage, indent=2, ensure_ascii=False) + "\n").encode()
                            (draft_dir / "base-usage.json").write_bytes(payload)
                            draft_usage_digest = sha(payload)
                            draft_options["usage_context"] = usage
                        propose_draft(source, sandbox, initial, direct=direct_draft, **draft_options)
                    else:
                        source.send_message(render("draft", issue=sandbox.case.instance.issue, patch=sandbox.case.patch)
                                            + "\nFixed calibration draft:\n" + calibration_draft.source)
                        initial(calibration_draft)

                finally:
                    source.agent.llm._submit_only = False
            if shared_repair:
                from .generation.shared_repair import repair_before_fork
                source.agent.llm._call_limit = draft_dispatch_limit
                shared_repair_digest = repair_before_fork(source, initial, draft_dispatch_limit)
        finally:
            save_usage(source, provider, draft_dir)
        if not initial.attempts:
            return histories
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
            challenges = historical_challenges(task.instance_id, task.issue, sandbox.case.patch)
        for arm in arms:
            branch_dir = output / arm
            branch_dir.mkdir()
            reviewer = CandidateReviewer(sandbox, branch_dir, guided=False)
            # Number attempts within each fork. A repaired shared anchor is
            # candidate-2 in the draft stage, and candidate-1 in each arm.
            anchor = {**draft, "artifact": "candidate-1.py"} if shared_repair and len(initial.attempts) == 2 else draft
            (branch_dir / anchor["artifact"]).write_bytes(files)
            reviewer.attempts.append(anchor)
            reviewer.save_screening()
            guided = arm in {"guided", "contrast", "judge", "repair", "review"}
            holes = targets["lines"]["targets"] if guided else []
            missing_arcs = targets["branches"]["targets"] if guided else []
            predicates = (
                changed_predicates(sandbox.case.head, sandbox.changed) if arm == "contrast" else []
            )
            examples = (
                disagreement_examples(predicates)
                if arm == "contrast" and contrast_mode == "disagreement"
                else []
            )
            prompt = refinement(arm, holes, missing_arcs, predicates, examples)
            if repair is not None and arm in {"repair", "review", "judge"}:
                prompt += "\nBase-revision usage and draft diagnosis:\n" + json.dumps(repair, ensure_ascii=False)
            with closing(source.fork()) as branch:
                branch.agent.llm._no_provider_reasoning = no_provider_reasoning
                branch.agent.llm._call_limit = dispatch_limit
                branch.agent._candidate_reviewer = reviewer
                try:
                    if arm in {"judge", "review"}:
                        judge_llm = create_model(judge_provider) if judge_provider else branch.agent.llm
                        if judge_provider:
                            judge_llm._call_limit = 1
                        try:
                            if refinement_protocol in {"probe", "repair_probe"}:
                                from .generation.review_probes import review_with_probe
                                review = review_with_probe(judge_llm, sandbox, draft, files)
                            else:
                                review = review_draft(judge_llm, sandbox.case.instance.issue,
                                                      sandbox.case.patch, files.decode(), contract=refinement_protocol in {"contract", "historical"},
                                                      challenges=challenges if arm == "judge" else ())
                        finally:
                            if judge_provider:
                                review_dir = branch_dir / "reviewer"
                                review_dir.mkdir()
                                save_model_usage(judge_llm, judge_provider, review_dir, [])
                                branch.agent.llm._call_limit -= len(judge_llm._dispatches)
                        if refinement_protocol == "historical":
                            review["historical_hypotheses"] = challenges if arm == "judge" else []
                        review["model"] = (judge_provider or provider).model
                        (branch_dir / "behavior-review.json").write_text(json.dumps(review, indent=2) + "\n")
                        prompt += judge_feedback(review)
                        if refinement_protocol in {"probe", "repair_probe"} and review["status"] == "gap":
                            prompt += "\nThis independent check passed on head and rejected a partial fix the draft accepted:\n" + review["probe"]
                    (branch_dir / "protocol.json").write_text(
                        json.dumps(
                            {
                                "draft_sha256": draft["sha256"],
                                **({"shared_repair_sha256": shared_repair_digest} if shared_repair else {}),
                                "draft_conversation": source.id.hex,
                                "draft_base_usage_sha256": draft_usage_digest,
                                "revision_conversation": branch.id.hex,
                                "base_examples": base_examples,
                                "evidence_router": evidence_router,
                                "prompts": manifest,
                                "common_coverage_targets": targets,
                                "uncovered_changed_lines_shown": holes or [],
                                "uncovered_changed_branches_shown": missing_arcs,
                                "arm": arm,
                                "changed_predicates_shown": predicates,
                                "revision_prompt": prompt,
                                "contrast_mode": contrast_mode if arm == "contrast" else None,
                                "disagreement_examples_shown": examples,
                            },
                            indent=2,
                        )
                    )
                    branch.send_message(prompt)
                    with span("agent.refine", arm=arm):
                        run_turn(branch)
                finally:
                    save_usage(branch, provider, branch_dir)
            histories[arm] = reviewer.attempts
    return histories
