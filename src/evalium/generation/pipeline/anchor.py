"""Bind the shared candidate, coverage targets and provenance before forking."""
from ...repository.patch_coordinates import source_patch
from ..revision.refinement import SharedDraft
from ..candidates.selection import coverage_targets


def make_anchor(draft, reviewer, plan, manifest, *, preflight_head, evidence_router, conversation,
                usage_digest, quality_digest, repair_digest):
    targets = coverage_targets(draft, preflight_head)
    files = (reviewer.output / draft["artifact"]).read_bytes()
    repair = None
    challenges = []
    if plan.protocol == "historical":
        from ..revision.contract_review import historical_challenges
        from ..context.writer_context import repair_context

        sandbox = reviewer.sandbox
        task = sandbox.case.instance
        repair = repair_context(sandbox.case.base, files.decode(), draft, retrieve=plan.base_examples,
                                changed_paths=sandbox.changed)
        challenges = historical_challenges(task.instance_id, task.issue, source_patch(sandbox.case))
    # A repaired anchor starts each fork as its first candidate.
    renumber = "draft_quality" in plan.flags or (plan.shared_repair and len(reviewer.attempts) == 2)
    return SharedDraft(
        candidate=draft,
        anchor_name="candidate-1.py" if renumber else draft["artifact"],
        source=files,
        targets=targets,
        provenance={
            **({"draft_quality_sha256": quality_digest} if quality_digest else {}),
            **({"shared_repair_sha256": repair_digest} if repair_digest else {}),
            "draft_conversation": conversation,
            "draft_base_usage_sha256": usage_digest,
            "base_examples": plan.base_examples,
            "evidence_router": evidence_router,
            **({"feedback_policy": reviewer.feedback_policy} if reviewer.feedback_policy else {}),
            "prompts": manifest,
            **({"writer_interventions": list(plan.flags)} if plan.flags else {}),
        },
        repair=repair,
        challenges=challenges,
    )
