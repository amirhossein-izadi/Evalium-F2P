"""Construct a writer's message and the matching record of visible evidence."""
import json
from dataclasses import dataclass

from ...artifacts import sha
from ...config.arms import EXTRA_ARMS
from .contrast import changed_predicates, disagreement_examples
from .coverage_context import coverage_context
from ..prompts import refinement
from ..prompts.rendering import (
    annotated_coverage_guidance, assertion_guidance, focused_refinement_context,
    scenario_extension_guidance, secondary_scenario_guidance,
)
from ..pipeline.runtime import create_conversation
from .scenario import supports_extension
from .triage import writer_triage


@dataclass(frozen=True)
class RevisionContext:
    prompt: str
    evidence: dict
    focused: bool
    contrast_mode: str | None
    examples: list

    def record(self, prompt):
        return {**self.evidence, "revision_prompt": prompt, "contrast_mode": self.contrast_mode,
                "disagreement_examples_shown": self.examples}


def prepare_context(sandbox, reviewer, draft, arm, settings, decision):
    anchor = reviewer.attempts[0]
    interventions = draft.provenance.get("writer_interventions", ())
    guided = arm in {*EXTRA_ARMS, "guided", "guided_context", "guided_focused", "contrast", "judge", "hardening_control", "repair", "review"}
    holes = draft.targets["lines"]["targets"] if guided else []
    missing_arcs = draft.targets["branches"]["targets"] if guided else []
    predicates = changed_predicates(sandbox.case.head, sandbox.changed) if arm == "contrast" else []
    examples = disagreement_examples(predicates) if arm == "contrast" and settings.contrast_mode == "disagreement" else []
    prompt = refinement("guided" if decision == "guided_fallback" else arm, holes, missing_arcs, predicates, examples)
    if arm == "guided_assertions":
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

    evidence = {
        "common_coverage_targets": draft.targets,
        "uncovered_changed_lines_shown": holes or [],
        "uncovered_changed_branches_shown": missing_arcs,
        **({"coverage_context_shown": excerpt} if arm == "guided_context" else {}),
        "arm": arm,
        **({"writer_triage_shown": triage} if triage else {}),
        "changed_predicates_shown": predicates,
    }
    return RevisionContext(prompt, evidence, settings.focused_context or arm == "guided_focused",
                           settings.contrast_mode if arm == "contrast" else None, examples)


def open_branch(source, sandbox, provider, output, reviewer, draft, settings, context):
    anchor = reviewer.attempts[0]
    interventions = draft.provenance.get("writer_interventions", ())
    prompt = context.prompt
    if context.focused:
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

    return branch, prompt
