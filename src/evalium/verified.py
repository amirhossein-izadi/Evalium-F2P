"""Run and resume cohorts on pinned SWE-bench Verified environments."""

import json
import math
import os
import platform
import re
import subprocess
import time
from copy import copy

from .artifacts import write_json
from .generation.diagnostics import INTERRUPTED_FORKS
from .generation.interventions import investigation_limit, validate_draft_policy
from .cache import digest, file_lock
from .case import sha
from .sandbox import configure_deadline, execution_timeout
from .cohort import EVIDENCE_SCHEMA, delivered, protocol_revision, track_generation
from .environments.build_inputs import lock_identity
from .environments.evidence import environment_digest
from .environments.swebench import require_swebench
from .environments.verified import (
    DATASET_REVISION,
    DATASET_URL,
    PUBLIC_COLUMNS,
    PYTHON,
    VERIFIED_PARQUET_SHA256,
    PublicTask,
    image_run,
    load_public,
    mode_only_changes,
    prepare_verified,
)
from .images import ImagePin
from .observability import span
from .results import summarize

__all__ = [
    "DATASET_REVISION",
    "DATASET_URL",
    "PUBLIC_COLUMNS",
    "PYTHON",
    "VERIFIED_PARQUET_SHA256",
    "PublicTask",
    "evaluate_instance",
    "evaluate_submission",
    "image_run",
    "load_public",
    "mode_only_changes",
    "prepare_verified",
    "protocol_revision",
    "verified",
]


def evaluate_instance(args, row, case_dir, provider, control):
    from .benchmark import MATCHED_CALLS, run_paired
    from .evaluation import final_score

    case_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    record = {"instance": row["instance_id"], "dataset_revision": DATASET_REVISION, "runs": [],
              "issue_has_python_test_definition": bool(re.search(r"^\s*def test_[A-Za-z0-9_]+\s*\(", row.get("problem_statement", ""), re.MULTILINE)),
              "base_commit": row["base_commit"], "phase": "prepare_environment", "status": "running"}
    def checkpoint():
        record["seconds"] = round(time.monotonic() - started, 3)
        write_json(case_dir / "result.json", record)

    def before_dispatch():
        if record["model_dispatch"] == "pending":
            record["model_dispatch"] = "started"
            checkpoint()

    checkpoint()
    try:
        pins = getattr(args, "image_pins", None)
        locked = json.loads(pins.read_text()) if pins and pins.exists() else {}
        entry = locked.get(row["instance_id"])
        pinned = ImagePin(**entry) if isinstance(entry, dict) else entry
        with prepare_verified(args.cache, row, args.pull, source=args.image_source, policy=args.image_policy,
                              pinned=pinned) as (image, sandbox, options):
            if getattr(args, "sandbox_timeout_seconds", None) is not None:
                configure_deadline(sandbox, args.sandbox_timeout_seconds)
                record["sandbox_timeout_seconds"] = args.sandbox_timeout_seconds
            digest = sandbox.provisioning.get("manifest_digest")
            if pins and (entry is None or digest and isinstance(entry, str)):
                with file_lock(pins.with_suffix(".lock")):
                    locked = json.loads(pins.read_text()) if pins.exists() else {}
                    value = {"image_id": sandbox.image, "manifest_digest": digest} if digest else sandbox.image
                    if locked.get(row["instance_id"]) not in (None, entry, value):
                        raise ValueError("Official image pin changed during provisioning")
                    locked[row["instance_id"]] = value
                    write_json(pins, locked)
            record.update(image_source=args.image_source, provisioning=sandbox.provisioning, image=image, image_id=sandbox.image, base_commit=row["base_commit"],
                          patch_sha256=sha(row["patch"].encode()), phase="preflight")
            if digest:
                record["image_manifest_digest"] = digest
            record["panel_attempts"] = []
            record["status"] = "no_preexisting_test_found" if not options else "preflight_failed"
            for option in options:
                sandbox.native_panel = option
                observations = [sandbox.observe(side, b"", "panel") for side in ("base", "head")]
                record["panel_attempts"].append({"panel": option, "observations": observations})
                checkpoint()
                if all(r["status"] == "passed" for r in observations):
                    record.update(status="ready", preflight=observations, panel=option,
                                  preflight_sha256=environment_digest(sandbox, option))
                    break
            if record["status"] == "ready" and args.control:
                candidate = control
                record.update(phase="control", control_sha256=sha(candidate))
                checkpoint()
                record["control"] = final_score(sandbox, candidate, audit=getattr(args, "audit_control", False))
                if not (record["control"]["behavioral_candidate"] and record["control"]["p2p"]["passed"]):
                    record["status"] = "control_failed"
                checkpoint()
            if record["status"] == "ready" and provider:
                record.update(phase="paired_generation", model_dispatch="pending")
                checkpoint()
                provenance = {
                    key: record[key] for key in (
                        "instance", "dataset_revision", "base_commit", "patch_sha256", "image", "image_id",
                        "image_source", "preflight_sha256"
                    )
                }
                if "sandbox_timeout_seconds" in record:
                    provenance["sandbox_timeout_seconds"] = record["sandbox_timeout_seconds"]
                if digest:
                    provenance["image_manifest_digest"] = digest
                with track_generation(before_dispatch):
                    record["runs"] = run_paired(
                        sandbox, provider, case_dir, provenance,
                        preflight_head=next(ob for ob in record["preflight"] if ob["revision"] == "head"),
                        contrast=args.contrast, contrast_mode=args.contrast_mode, judge=getattr(args, "judge", False),
                        calls_per_stage=getattr(args, "calls_per_stage", None) or MATCHED_CALLS,
                        refinement_protocol=getattr(args, "refinement_protocol", "legacy"), base_examples=args.base_examples,
                        prompt_profile=args.prompt_profile, evidence_router=getattr(args, "evidence_router", None),
                        draft_access_context=getattr(args, "draft_access_context", False),
                        feedback_policy=getattr(args, "feedback_policy", None),
                        writer_interventions=getattr(args, "writer_interventions", ()),
                        **({"reverse_guided": args.instances.index(row["instance_id"]) % 2 == 1}
                           if {"paired_focus", "coverage_context", "paired_refinement"}.intersection(getattr(args, "writer_interventions", ())) else {}),
                    )
                if any(run["status"] in INTERRUPTED_FORKS for run in record["runs"]):
                    record.update(status="partial_generation", phase="complete")
                record["solved_by_arm"] = {
                    arm["arm"]: delivered(arm)
                    for arm in record["runs"]
                }
            if record["status"] == "ready":
                record["phase"] = "complete"
    except Exception as exc:  # noqa: BLE001 - persist failures and continue the cohort
        record["status"] = "error"
        record["error_type"] = type(exc).__name__
        if record["phase"] == "paired_generation":
            from openhands.sdk.conversation.exceptions import ConversationRunError

            if isinstance(exc, ConversationRunError):
                # The exception text may contain provider payloads. Preserve only the typed cause.
                record["conversation_cause"] = type(exc.original_exception).__name__
        if isinstance(exc, ValueError):
            record["detail"] = str(exc)
        elif isinstance(exc, subprocess.CalledProcessError):
            record["exit_code"] = exc.returncode
            record["executable"] = exc.cmd[0]
    if record.get("model_dispatch") == "started":
        from .generation.diagnostics import stage_failures

        stages = ["draft", *(p.name for p in case_dir.iterdir() if p.is_dir() and p.name != "draft")]
        failures = stage_failures(case_dir, stages)
        if failures:
            record["conversation_errors"] = failures
    record["finished"] = True
    checkpoint()
    return record


def evaluate_row(args, row, output, provider, control):
    instance = row["instance_id"]
    with span("instance", instance=instance) as fields:
        record = evaluate_instance(args, row, output / instance, provider, control)
        fields.update(outcome=record["status"], phase=record["phase"], error_type=record.get("error_type"))
        return record


def verified(args, output, *, schedule=None):
    from .cohort import cohort_directory, recovery_record
    from .generation.prompts import prompt_manifest
    from .provider import Provider

    if len(args.instances) != len(set(args.instances)):
        raise ValueError("Each Verified instance must appear once")
    require_swebench()
    with span("dataset.public"):
        rows = load_public(args.cache, args.instances)
    control = args.control.read_bytes() if args.control else None
    from .benchmark import MATCHED_CALLS, generation_arms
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
    output = output.resolve()
    if getattr(args, "image_pins", None) is None:
        args = copy(args)
        args.image_pins = output / "images.json"
    with cohort_directory(output, args.resume):
        manifest_path = output / "cohort.json"
        previous = json.loads(manifest_path.read_text()) if args.resume else {}
        if args.resume and (
            previous.get("build_inputs_sha256") != spec.get("build_inputs_sha256")
            or previous.get("feedback_policy") != feedback_policy
            or previous.get("draft_access_context", False) != draft_access
            or previous.get("writer_interventions", []) != interventions
            or any(previous.get(k, "published" if k == "image_source" else None) != v for k, v in spec.items())
        ):
            raise ValueError("Resume requires the original cohort, model, intervention, budget and control")
        records = {}
        checkpoints = {}
        if args.resume:
            for instance in args.instances:
                with file_lock(output / ".case-locks" / instance):
                    record = recovery_record(output / instance, arms)
                    state = output / instance / "result.json"
                    if record is None and state.exists():
                        checkpoints[instance] = digest(state)
                if record is not None:
                    records[instance] = record
        remaining = len(rows) - len(records)
        provider = None
        reservation = previous.get("estimated_reservation_usd")
        if args.generate and remaining:
            with span("model.catalog"):
                if writer_settings is None:
                    provider = Provider.load(args.model, args.secrets_file)
                else:
                    provider = Provider.load(args.model, args.secrets_file, writer_settings=writer_settings)
            settings = provider.runtime_settings()
            if revision == 8 and settings.get("writer_thinking") == "default":
                settings.pop("writer_thinking")
            if args.resume and previous.get("model_settings") != settings:
                raise ValueError("Resume requires the original recorded token limits and reasoning settings")
            spec["model_settings"] = settings
            if getattr(args, "calls_per_stage", None) or refinement == "historical" or (revision >= 9 and "review_protocol" in spec):
                limits = spec["review_protocol"]
                calls = limits["draft_call_limit"] + len(arms) * limits["stage_call_limit"]
                rate = provider.reserved_dispatch_cost_usd(calls)
            else:
                rate = provider.reserved_cost_usd(len(arms))
            if not args.resume:
                reservation = rate * len(rows)
            if reservation is None or not math.isfinite(reservation) or reservation < 0:
                raise ValueError("Invalid estimated reservation for the cohort")
            # Leave the original worst-case allowance for every completed slot.
            required = rate * remaining + reservation * len(records) / len(rows)
            if (args.budget_usd is None or not math.isfinite(args.budget_usd)
                    or not math.isfinite(required) or rate < 0 or required > args.budget_usd):
                raise ValueError(f"The estimated cohort reservation requires ${required:.4f}")
        if not args.resume:
            write_json(manifest_path, {**spec, "estimated_reservation_usd": reservation})
        def save():
            write_json(output / "verified.json", [records[i] for i in args.instances if i in records])
            write_json(output / "summary.json", summarize(output))

        save()
        pending = [row for row in rows if row["instance_id"] not in records]
        outcomes = (schedule(args, pending, output, provider, control, arms, checkpoints) if schedule else
                    (evaluate_row(args, row, output, provider, control) for row in pending))
        for record in outcomes:
            records[record["instance"]] = record
            save()
    return 0 if all(r["status"] == "ready" for r in records.values()) else 1


def evaluate_submission(args):
    """Use the benchmark evaluator on immutable input bytes from another agent."""
    from types import SimpleNamespace

    require_swebench()
    row, = load_public(args.cache, [args.instance_id])
    candidate = args.candidate.read_bytes()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "selected.py").write_bytes(candidate)
    settings = SimpleNamespace(cache=args.cache, pull=False, image_source=args.image_source,
                               image_policy=args.image_policy, control=True, audit_control=True)
    record = evaluate_instance(settings, row, output, None, candidate)
    score = record.get("control", {})
    write_json(output / "report.json", {
        "instance": row["instance_id"], "dataset_revision": DATASET_REVISION,
        "base_commit": row["base_commit"], "patch_sha256": sha(row["patch"].encode()),
        "candidate_sha256": sha(candidate), "image_id": record.get("image_id"),
        **({"image_manifest_digest": record["image_manifest_digest"]} if "image_manifest_digest" in record else {}),
        "image_source": args.image_source, "status": record["status"], "phase": record["phase"],
        "verdict": score.get("verdict", "environment_unavailable"), "score": score,
    })
    return 0 if record["status"] == "ready" else 1
