"""Run or resume generation, freeze candidates, and publish measurements."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ..artifacts import sha, write_json
from ..research.behavior_overlap import write_behavior_overlap
from ..orchestration.cohort import cohort_directory, retryable_before_generation
from ..environments.mirror import is_sha256
from ..environments.swebench import require_swebench
from ..environments.images import ImagePin
from ..observability import recording, span
from ..observability.journal import execution_summary, worker_digest
from ..results import compare_models
from ..research.freeze import freeze, read_frozen
from ..research.study import compare_developer
from ..orchestration.verified import verified
from .manifest import load_experiment


def publish_stage(target, build):
    if target.exists():
        return
    with TemporaryDirectory(dir=target.parent, prefix=".stage-") as tmp:
        staged = Path(tmp) / "output"
        panel = target.parent.name == "panels"
        with span("postfreeze.panel" if panel else "artifact." + target.name, instance=target.name if panel else None):
            build(staged)
        staged.rename(target)


def _pin_identity(entry):
    if isinstance(entry, dict):
        pin = ImagePin(**entry)
        return pin.image_id, pin.manifest_digest
    if not isinstance(entry, str) or not is_sha256(entry):
        raise ValueError("Expected a recorded sha256 image identity")
    return entry, None


def _validate_resume_pins(path, pins):
    if not path.is_file():
        raise ValueError("Experiment image pins are missing; restore the recorded images.json before resuming")
    current = json.loads(path.read_bytes())
    for instance, entry in pins.items():
        expected_id, expected_digest = _pin_identity(entry)
        if instance not in current:
            raise ValueError(f"Experiment image pin for {instance} is missing")
        image_id, digest = _pin_identity(current[instance])
        if image_id != expected_id or (expected_digest is not None and digest != expected_digest):
            raise ValueError(f"Experiment image pin for {instance} differs from the recorded identity")


def prepare_experiment(path, cache, *, seed_pins=None, jobs=None, selection=None):
    """Use the same pre-dispatch validation for dry runs, execution and resume."""
    plan, panels, manifest = load_experiment(path)
    if selection is not None:
        from ..research.cohort_screen import prepare

        assignment = prepare(selection, cache, panel_per_repo=0)
        if assignment["instances"] != plan.instances:
            raise ValueError("Manifest must match the preregistered instance IDs and their order")
        manifest["selection_sha256"] = assignment["selection_sha256"]
    if jobs is not None:
        if jobs < 1:
            raise ValueError("jobs must be positive")
        manifest["jobs"] = jobs
    pins = None
    if seed_pins is not None:
        raw = seed_pins.read_bytes()
        document = json.loads(raw)
        if not isinstance(document, dict) or not set(plan.instances) <= document.keys():
            raise ValueError("Image pins must cover every assigned instance")
        pins = {instance: document[instance] for instance in plan.instances}
        for entry in pins.values():
            _pin_identity(entry)
        manifest["initial_image_pins_sha256"] = sha(raw)
    return plan, panels, manifest, pins


def run_experiment(path, output, cache, secrets_file, resume, *, schedule=None, seed_pins=None, jobs=None, selection=None):
    plan, panels, manifest, pins = prepare_experiment(
        path, cache, seed_pins=seed_pins, jobs=jobs, selection=selection,
    )
    if schedule is None and jobs is not None and jobs > 1:
        from functools import partial
        from .parallel import parallel_rows

        schedule = partial(parallel_rows, jobs=jobs)
    require_swebench()
    output = output.resolve()
    with cohort_directory(output, resume, "experiment.json"):
        manifest_path = output / "experiment.json"
        if resume and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Experiment configuration differs from the original run")
        if pins is not None:
            image_path = output / "images.json"
            if resume:
                _validate_resume_pins(image_path, pins)
            else:
                write_json(image_path, pins)
        if not resume:
            write_json(manifest_path, manifest)
        with recording(output, resumed=resume, assigned=len(plan.instances)) as trace:
            result = execute_models(plan, panels, output, cache, secrets_file, schedule=schedule, jobs=jobs or 1)
            result["execution_all_attempts"] = execution_summary(output)
            write_json(output / "results.json", result)
            trace["outcome"] = result["stage"]
            return 0 if result.get("machine_stage") == "complete" else 1


def execute_models(plan, panels, output, cache, secrets_file, *, schedule=None, jobs=1):
    if (output / "frozen").is_dir():
        from ..leakage.selection import verify_frozen_selections

        verify_frozen_selections(output, read_frozen(output / "frozen"))
    report = {"models": {}, "panels": {}, "stage": "generation"}
    report_path = output / "results.json"
    write_json(report_path, report)
    candidates = []
    complete = True
    frozen = output / "frozen"
    sealed = frozen.is_dir()
    pending = []
    for model in plan.models:
        destination = output / "models" / model.label
        args = SimpleNamespace(
            instances=plan.instances,
            cache=cache,
            model=model.model,
            control=None,
            calls_per_stage=plan.calls_per_stage,
            sandbox_timeout_seconds=plan.sandbox_timeout_seconds,
            judge=plan.judge,
            refinement_protocol=plan.refinement_protocol,
            contrast=plan.contrast != "off",
            contrast_mode=plan.contrast,
            base_examples=plan.base_examples,
            prompt_profile=plan.prompt_profile,
            evidence_router=plan.evidence_router,
            draft_access_context=plan.draft_access_context,
            feedback_policy=plan.feedback_policy,
            writer_interventions=plan.writer_interventions,
            generate=True,
            pull=False,
            image_source=plan.image_source,
            image_policy=plan.image_policy,
            image_pins=output / "images.json",
            writer_settings=model.writer_settings.model_dump(exclude_none=True) if model.writer_settings else None,
            secrets_file=secrets_file,
            budget_usd=model.budget_usd,
            resume=(destination / "cohort.json").exists(),
        )
        with span("model.cohort", model=model.model) as fields:
            if not sealed:
                if schedule is None:
                    verified(args, destination)
                else:
                    verified(args, destination, schedule=schedule)
            summary = json.loads((destination / "summary.json").read_text())
            model_complete = summary["infrastructure_counts"] == {"ready": len(plan.instances)}
            fields["outcome"] = "complete" if model_complete else "complete_with_gaps"
        complete = complete and model_complete
        report["models"][model.label] = summary
        for instance in summary["instances"]:
            case_dir = destination / instance["instance"]
            checkpoint = case_dir / "result.json"
            if not sealed and checkpoint.exists() and retryable_before_generation(json.loads(checkpoint.read_text())):
                pending.append({"model": model.label, "instance": instance["instance"]})
            for arm, outcome in instance["arms"].items():
                if outcome["status"] == "evaluated":
                    candidates.append(case_dir / arm)
        write_json(report_path, report)
    report["paired_model_comparisons"] = compare_models(report["models"])
    if pending:
        report.update(stage="awaiting_pre_generation_retry", machine_stage="complete_with_gaps",
                      pre_generation_retries_pending=pending)
        write_json(report_path, report)
        if candidates:
            report["partial_evaluation"] = evaluate_partial(candidates, plan, output, cache, jobs=jobs)
            write_json(report_path, report)
        return report
    if sealed:
        return evaluate_frozen(plan, panels, output, cache, report, complete, jobs=jobs, secrets_file=secrets_file)
    if not candidates:
        report["stage"] = "no_candidates"
        if panels and plan.compare_originals:
            report["behavior_overlap"] = write_behavior_overlap(plan, panels, output, [])
        write_json(report_path, report)
        return report
    publish_stage(frozen, lambda stage: freeze(candidates, stage, cache))
    return evaluate_frozen(plan, panels, output, cache, report, complete, jobs=jobs, secrets_file=secrets_file)


def evaluate_partial(candidates, plan, output, cache, *, jobs=1):
    """Freeze terminal candidates without sealing slots that still need generation."""
    fingerprints = [
        [source.relative_to(output).as_posix(), sha((source / "report.json").read_bytes()),
         sha((source / "selected.py").read_bytes())]
        for source in sorted(candidates)
    ]
    worker_sha256 = worker_digest()
    key = sha(json.dumps([worker_sha256, fingerprints], separators=(",", ":")).encode())
    root = output / "partial" / key
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / "frozen"
    publish_stage(frozen, lambda stage: freeze(candidates, stage, cache))
    entries = read_frozen(frozen)
    result = {
        "status": "provisional",
        "worker_sha256": worker_sha256,
        "assigned_prs": len(plan.instances),
        "instances_with_candidates": sorted({entry["instance"] for entry in entries}),
        "frozen_candidates": len(entries),
        "freeze": (frozen / "freeze.json").relative_to(output).as_posix(),
    }
    if plan.compare_originals:
        dest = root / "developer"
        dataset = cache / "verified.parquet"
        publish_stage(dest, lambda stage: compare_developer(frozen, dataset, stage, cache, "", official=True, jobs=jobs))
        result["developer_comparison"] = (dest / "comparison.json").relative_to(output).as_posix()
    return result


def evaluate_frozen(plan, panels, output, cache, report, complete, *, jobs=1, secrets_file=None):
    """Run post-generation measurements against already sealed candidates."""
    frozen = output / "frozen"
    report_path = output / "results.json"
    entries = read_frozen(frozen)
    report.update(stage="post_freeze", frozen_candidates=len(entries))
    write_json(report_path, report)
    dataset = cache / "verified.parquet"
    comparisons = []
    if plan.compare_originals:
        dest = output / "developer"
        publish_stage(dest, lambda stage: compare_developer(frozen, dataset, stage, cache, "", official=True, jobs=jobs))
        comparisons = json.loads((dest / "comparison.json").read_text())
        report["developer_status"] = {r["instance"]: r["status"] for r in comparisons}
        complete = complete and all(r["status"] == "evaluated" for r in comparisons)
    from ..research.review.packets import prepare_packet
    from ..orchestration.verified import load_public
    review = output / "review"
    def review_stage(stage):
        public = load_public(cache, plan.instances)
        prepare_packet(frozen, public, comparisons, stage)
    publish_stage(review, review_stage)
    packet = json.loads((review / "packet.json").read_text())
    report["semantic_review"] = {"status": "awaiting_review" if packet["items"] else "no_eligible_items",
                                 "items": len(packet["items"]), "packet": "review/packet.json"}
    write_json(report_path, report)
    from ..discrimination import discriminate
    for instance, (panel, expected_hash) in panels.items():
        if sha(panel.read_bytes()) != expected_hash:
            raise ValueError(f"Panel changed during generation: {instance}")
        if not any(row["instance"] == instance for row in entries):
            report["panels"][instance] = "no_candidate"
            complete = False
            continue
        dest = output / "panels" / instance
        dest.parent.mkdir(exist_ok=True)
        def audit(stage, panel=panel):
            discriminate(SimpleNamespace(frozen=frozen, panel=panel, output=stage, cache=cache, official=True,
                                         developer_dataset=dataset if plan.compare_originals else None))
        publish_stage(dest, audit)
        status = json.loads((dest / "discrimination.json").read_text())["status"]
        report["panels"][instance] = status
        complete = complete and status == "complete"
    if panels and plan.compare_originals:
        report["behavior_overlap"] = write_behavior_overlap(plan, panels, output, entries)
    from ..leakage import audit_experiment

    leakage = audit_experiment(output, cache=cache, developer_dataset=dataset if plan.compare_originals else None)
    write_json(output / "leakage-audit.json", leakage)
    report["leakage_audit"] = {"status": leakage["status"], "hits": len(leakage["hits"]),
                              "developer_markers_checked": leakage.get("developer_markers_checked"),
                              "developer_scope": leakage.get("developer_scope"),
                              "marker_scope": leakage.get("marker_scope"),
                              "possible_public_derivations": len(leakage.get("review_hints", [])),
                              "scanned_files": leakage["scanned_files"],
                              "public_source_matches": len(leakage["public_source_matches"])}
    if leakage["status"] != "clean":
        complete = False
    if getattr(plan, "semantic_judges", ()) and packet["items"]:
        from .semantic import review_frozen

        report["stage"] = "semantic_review"
        write_json(report_path, report)
        report["semantic_review"].update(review_frozen(plan, output, secrets_file))
    report["machine_stage"] = "complete" if complete else "complete_with_gaps"
    report["stage"] = (
        "awaiting_review" if report["semantic_review"]["status"] in {"awaiting_review", "needs_adjudication"}
        else report["machine_stage"]
    )
    write_json(report_path, report)
    return report
