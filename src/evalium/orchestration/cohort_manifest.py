"""Freeze the verified cohort settings and validate requests to resume it."""
import os
import platform

from ..artifacts import sha
from ..config.arms import generation_arms
from ..config.writer import investigation_limit, validate_draft_policy
from ..environments.build_inputs import lock_identity
from ..environments.verified import DATASET_REVISION
from ..execution.sandbox import execution_timeout
from .cohort import EVIDENCE_SCHEMA, protocol_revision


def cohort_spec(args, control):
    from ..generation.prompts import prompt_manifest
    from ..benchmark import MATCHED_CALLS
    arms = generation_arms(contrast=args.contrast, judge=getattr(args, "judge", False),
                           refinement_protocol=getattr(args, "refinement_protocol", "legacy"),
                           writer_interventions=getattr(args, "writer_interventions", ())) if args.generate else []
    writer_settings = getattr(args, "writer_settings", None)
    refinement = getattr(args, "refinement_protocol", "legacy")
    revision = protocol_revision(refinement, writer_settings is not None)
    draft_access = args.generate and getattr(args, "draft_access_context", False)
    feedback_policy = getattr(args, "feedback_policy", None) if args.generate else None
    interventions = list(getattr(args, "writer_interventions", ())) if args.generate else []
    validate_draft_policy(interventions, draft_access, getattr(args, "calls_per_stage", None))
    spec = {"protocol_revision": revision, "evidence_schema": EVIDENCE_SCHEMA, "instances": args.instances, "dataset_revision": DATASET_REVISION, "arms": arms,
            "base_examples": args.base_examples if args.generate else None,
            **({"evidence_router": args.evidence_router} if args.generate and getattr(args, "evidence_router", None) else {}),
            **({"draft_access_context": draft_access} if draft_access else {}),
            **({"feedback_policy": feedback_policy} if feedback_policy else {}),
            **({"writer_interventions": interventions} if interventions else {}),
            "prompts": prompt_manifest(args.prompt_profile, refinement, "judge" in arms,
                                       draft_access_context=draft_access, writer_interventions=interventions) if args.generate else None,
            "contrast_mode": args.contrast_mode if args.contrast else None,
            "model": args.model if args.generate else None, "budget_usd": args.budget_usd,
            "control_sha256": sha(control) if control is not None else None}
    if writer_settings is not None:
        spec["writer_settings"] = writer_settings
    if refinement != "legacy":
        spec["refinement_protocol"] = refinement
    if "judge" in arms or refinement != "legacy":
        calls = getattr(args, "calls_per_stage", None) or MATCHED_CALLS
        spec["review_protocol"] = {"stage_call_limit": calls, "draft_call_limit": calls,
                                   "direct_draft": not {"explore_draft", "phased_draft"}.intersection(interventions),
                                   **({"investigation_call_limit": investigation_limit(calls, interventions)} if "phased_draft" in interventions else {}),
                                   **({"draft_lookup_calls": calls - 2} if "explore_draft" in interventions else {}),
                                   "reviewer_shares_writer_budget": "judge" in arms}
    if refinement == "repair_probe":
        spec["review_protocol"]["shared_repair_call_limit"] = 1
        spec["review_protocol"]["repair_within_draft_limit"] = True
    spec["image_source"] = getattr(args, "image_source", "published")
    spec.update(lock_identity())
    spec["sandbox"] = {"network": "none", "read_only": True, "user": "65534:65534",
                       "memory_limit": "256m", "cpus": 1, "pids_limit": 64,
                       "timeout_seconds": execution_timeout(getattr(args, "sandbox_timeout_seconds", None)),
                       "tmpfs_mb": 16}
    spec["host"] = {"platform": platform.platform(), "machine": platform.machine(),
                    "cpu_count": os.cpu_count(), "python": platform.python_version()}
    return spec


def validate_resume(previous, spec):
    if (
        previous.get("build_inputs_sha256") != spec.get("build_inputs_sha256")
        or previous.get("feedback_policy") != spec.get("feedback_policy")
        or previous.get("draft_access_context", False) != spec.get("draft_access_context", False)
        or previous.get("writer_interventions", []) != spec.get("writer_interventions", [])
        or any(previous.get(k, "published" if k == "image_source" else None) != v for k, v in spec.items())
    ):
        raise ValueError("Resume requires the original cohort, model, intervention, budget and control")
