"""Run one refinement fork and record exactly what its writer saw."""

import json
from contextlib import closing
from dataclasses import dataclass

from ..artifacts import write_json
from ..case import sha
from ..contrast import changed_predicates, disagreement_examples
from ..observability import span
from ..provider import Provider
from .behavior_judge import feedback, review_draft
from .coverage_context import coverage_context
from .interventions import HARDENING_ARMS
from .prompts import refinement
from .prompts.rendering import (
    annotated_coverage_guidance, deduplication_guidance, final_submission_guidance,
    focused_refinement_context, scenario_extension_guidance, secondary_scenario_guidance,
)
from .refinement_trial import EXTRA_ARMS, continuation
from .runtime import create_conversation, create_model, run_turn
from .scenario import screen_preservation, supports_extension
from .tools.submission import CandidateReviewer
from .triage import writer_triage
from .usage import save_model_usage, save_usage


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


@dataclass(frozen=True)
class SharedDraft:
    candidate: dict
    anchor_name: str
    source: bytes
    targets: dict
    provenance: dict
    repair: dict | None
    challenges: list


def _review_feedback(branch, sandbox, provider, draft, arm, output, settings, training=None):
    judge_provider = settings.judge_provider
    protocol = settings.protocol
    writer = branch.agent.llm
    judge = create_model(judge_provider) if judge_provider else writer
    if judge_provider:
        judge._call_limit = 1
    try:
        if training is not None:
            from .contract_probe import review_training

            compact = "compact_review" in draft.provenance["writer_interventions"]
            if compact:
                from .contract_probe import economical_review

                review = economical_review(judge, judge_provider or provider, training, draft)
            else:
                review = review_training(judge, training, draft)
        elif protocol in {"probe", "repair_probe"}:
            from .review_probes import review_with_probe

            review = review_with_probe(judge, sandbox, draft.candidate, draft.source)
        else:
            review = review_draft(judge, sandbox.case.instance.issue, sandbox.case.patch,
                                  draft.source.decode(), contract=protocol in {"contract", "historical", "hardening"},
                                  challenges=draft.challenges if arm == "judge" else ())
    finally:
        if judge_provider:
            review_dir = output / "reviewer"
            review_dir.mkdir()
            save_model_usage(judge, judge_provider, review_dir, [])
            writer._call_limit -= len(judge._dispatches)
    if protocol == "historical":
        review["historical_hypotheses"] = draft.challenges if arm == "judge" else []
    review["model"] = (judge_provider or provider).model
    (output / "behavior-review.json").write_text(json.dumps(review, indent=2) + "\n")
    if training is not None:
        from .contract_probe import verified_feedback

        return verified_feedback(review)
    prompt = feedback(review)
    if protocol in {"probe", "repair_probe"} and review["status"] == "gap":
        prompt += "\nThis independent check passed on head and rejected a partial fix the draft accepted:\n" + review["probe"]
    return prompt


def refine_arm(source, sandbox, provider, output, arm, draft, settings):
    output.mkdir()
    reviewer = CandidateReviewer(sandbox, output, guided=False, feedback_policy=settings.feedback_policy,
                                 grounded_tools=settings.grounded_tools, adaptive_writer=settings.adaptive_writer,
                                 api_diagnostics=settings.api_diagnostics)
    interventions = draft.provenance.get("writer_interventions", ())
    reviewer.public_only = "public_surface" in interventions
    reviewer.deduplicate = "deduplicate_submissions" in interventions
    v2 = arm in HARDENING_ARMS and "hardening_v2" in interventions
    anchor = draft.candidate
    if draft.anchor_name != anchor["artifact"]:
        anchor = {**anchor, "artifact": draft.anchor_name}
    (output / draft.anchor_name).write_bytes(draft.source)
    reviewer.attempts.append(anchor)
    reviewer.save_screening()

    hardening = None
    decision = None
    if arm in HARDENING_ARMS and settings.protocol == "hardening":
        from .hardening import Hardening, review_policy, route_review
        from .training_edits import training_rivals

        if "behavioral_rivals" in interventions:
            rivals = training_rivals(sandbox, targeted=True, behavioral=True)
        elif "targeted_rivals" in interventions:
            rivals = training_rivals(sandbox, targeted=True)
        else:
            rivals = training_rivals(sandbox, diverse=True) if v2 else training_rivals(sandbox)
        hardening = Hardening(sandbox, output, rivals=rivals, isolated="isolated_assertions" in interventions)
        hardening.gap_assertions = "gap_assertions" in interventions
        if "adaptive_hardening" in interventions:
            first = hardening.measure(anchor)
            if "behavioral_rivals" in interventions:
                from .rival_validation import proof_digest, qualify

                first = qualify(hardening, first, anchor)
            hardening.rows.append(first)
            measured = review_policy(first, hardening.controls)
            decision = route_review(measured, arm, interventions)
            if decision != "review_gap":
                review = {"status": "skipped", "reason": decision, "dispatches": 0, "model": provider.model}
                write_json(output / "behavior-review.json", review)
                hardening.review_sha = sha((output / "behavior-review.json").read_bytes())
                if decision in {"no_rivals", "no_confirmed_gap", "all_detected"}:
                    from .saturation import skipped_usage

                    hardening.save(first)
                    write_json(output / "usage.json", {**skipped_usage(provider.model), "skip_reason": decision,
                                                       "dispatch_limit": settings.dispatch_limit})
                    write_json(output / "protocol.json", {
                        **draft.provenance, "arm": arm, "draft_sha256": anchor["sha256"],
                        "review_sha256": hardening.review_sha, "adaptive_decision": decision,
                        "measured_opportunity": measured,
                        "common_coverage_targets": draft.targets, "uncovered_changed_lines_shown": [],
                        "uncovered_changed_branches_shown": [],
                    })
                    return reviewer.attempts

    guided = arm in {*EXTRA_ARMS, "guided", "guided_context", "guided_focused", "contrast", "judge", "hardening_control", "repair", "review"}
    holes = draft.targets["lines"]["targets"] if guided else []
    missing_arcs = draft.targets["branches"]["targets"] if guided else []
    predicates = changed_predicates(sandbox.case.head, sandbox.changed) if arm == "contrast" else []
    examples = disagreement_examples(predicates) if arm == "contrast" and settings.contrast_mode == "disagreement" else []
    prompt = refinement("guided" if decision == "guided_fallback" else arm, holes, missing_arcs, predicates, examples)
    if arm == "guided_assertions":
        from .prompts.rendering import assertion_guidance

        prompt += "\n" + assertion_guidance()
    excerpt = ""
    if arm == "guided_context":
        excerpt = coverage_context(sandbox.case.head, sandbox.changed, holes, missing_arcs)
        if excerpt:
            prompt += "\n" + annotated_coverage_guidance(excerpt)
    triage = None
    if ("scenario_extension" in interventions and anchor["behavioral_candidate"]
            and supports_extension(draft.source)):
        reviewer.scenario_anchor = draft.source
        prompt += "\n" + scenario_extension_guidance()
    elif settings.adaptive_writer:
        if anchor["behavioral_candidate"]:
            prompt += "\n" + secondary_scenario_guidance()
        else:
            triage = writer_triage(anchor, coverage_visible=guided)
            if triage:
                prompt += "\nDraft repair evidence:\n" + json.dumps(triage)
    if draft.repair is not None and arm in {"repair", "review", "judge", "hardening_control"} and decision != "guided_fallback":
        prompt += "\nBase-revision usage and draft diagnosis:\n" + json.dumps(draft.repair, ensure_ascii=False)

    focused = settings.focused_context or arm == "guided_focused"
    if focused:
        usage = "Unavailable."
        if digest := draft.provenance.get("draft_base_usage_sha256"):
            base_usage = (output.parent / "draft" / "base-usage.json").read_bytes()
            if sha(base_usage) != digest:
                raise ValueError("Base usage evidence changed before refinement")
            usage = base_usage.decode()
        prompt = focused_refinement_context(
            issue=sandbox.case.instance.issue,
            patch=sandbox.case.patch,
            behavior=anchor["behavior"],
            source=draft.source.decode(),
            screening=json.dumps(reviewer.feedback(anchor), ensure_ascii=False),
            usage=usage,
        ) + "\n" + prompt
        branch = create_conversation(
            sandbox, provider, output, reviewer,
            base_examples=draft.provenance["base_examples"],
            evidence_router=draft.provenance.get("evidence_router"),
            prompt_profile=settings.prompt_profile,
            study_manifest=draft.provenance["prompts"],
            iterations_per_turn=settings.dispatch_limit,
            grounded_tools=settings.grounded_tools,
            class_summaries=settings.adaptive_writer,
            check_test=settings.check_test,
        )
    else:
        if "draft_quality" in interventions and len(json.loads(
                (output.parent / "draft" / "screening.json").read_bytes())) > 1:
            prompt += "\nUse this selected draft and its verification for revision:\n" + draft.source.decode()
            prompt += "\n" + json.dumps(reviewer.feedback(anchor))
        branch = source.fork()

    with closing(branch):
        branch.agent.llm.evalium_native_single_call = "native_single_call" in interventions
        branch.agent.llm.evalium_single_submission = "single_submission" in interventions
        branch.agent.llm.evalium_recover_submissions = "recover_submissions" in interventions
        branch.agent.llm._no_provider_reasoning = settings.no_provider_reasoning
        branch.agent.llm._call_limit = settings.dispatch_limit
        branch.agent._candidate_reviewer = reviewer
        try:
            if arm in {"judge", "review"} and decision in {None, "review_gap"}:
                training = hardening if "contract_hardening" in interventions else None
                prompt += _review_feedback(branch, sandbox, provider, draft, arm, output, settings, training)
            if "final_submission" in draft.provenance.get("writer_interventions", ()):
                writer = branch.agent.llm
                remaining = writer._call_limit - len(writer._dispatches)
                if remaining > 0:
                    writer._final_submission = True
                    prompt += "\n" + final_submission_guidance(remaining)
            if reviewer.deduplicate:
                prompt += "\n" + deduplication_guidance()
            review_sha = sha((output / "behavior-review.json").read_bytes()) if v2 else None
            protocol = {
                **({"qualification_sha256": proof_digest(hardening.qualification)}
                   if hardening and hardening.qualification is not None else {}),
                **({"adaptive_decision": decision, "measured_opportunity": measured} if decision else {}),
                **({"review_sha256": review_sha} if v2 else {}),
                "draft_sha256": draft.candidate["sha256"],
                **draft.provenance,
                "revision_conversation": branch.id.hex,
                **({"revision_context": "focused"} if focused else {}),
                "common_coverage_targets": draft.targets,
                "uncovered_changed_lines_shown": holes or [],
                "uncovered_changed_branches_shown": missing_arcs,
                **({"coverage_context_shown": excerpt} if arm == "guided_context" else {}),
                "arm": arm,
                **({"writer_triage_shown": triage} if triage else {}),
                "changed_predicates_shown": predicates,
                "revision_prompt": prompt,
                "contrast_mode": settings.contrast_mode if arm == "contrast" else None,
                "disagreement_examples_shown": examples,
            }
            (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
            with span("agent.refine", arm=arm):
                if hardening is not None:
                    hardening.review_sha = review_sha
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
                            arm, reviewer.attempts, completed=completed, used=len(writer._dispatches),
                            ceiling=writer._call_limit, final_submission="final_submission" in interventions,
                        )
                        protocol["continuation"] = step
                        write_json(output / "protocol.json", protocol)
                        if step["status"] == "requested":
                            reviewer.limit = 3  # Anchor, first revision and one further submission.
                            branch.send_message(step["prompt"])
                            run_turn(branch)
        finally:
            save_usage(branch, provider, output)
    if "preserve_on_gain" in interventions:
        screen_preservation(reviewer)
    return reviewer.attempts
