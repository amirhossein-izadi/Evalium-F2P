"""Run or resume generation, freeze candidates, and publish measurements."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ..artifacts import write_json
from ..behavior_overlap import write_behavior_overlap
from ..case import sha
from ..cohort import cohort_directory, retryable_before_generation
from ..environments.mirror import is_sha256
from ..environments.swebench import require_swebench
from ..images import ImagePin
from ..observability import recording, span
from ..observability.journal import worker_digest
from ..results import compare_models
from ..study import compare_developer, freeze, read_frozen
from ..verified import verified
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


def run_experiment(path, output, cache, secrets_file, resume, *, schedule=None, seed_pins=None, jobs=None):
    plan, panels, manifest = load_experiment(path)
    if jobs is not None:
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
            result = execute_models(plan, panels, output, cache, secrets_file, schedule=schedule)
            trace["outcome"] = result["stage"]
            return 0 if result.get("machine_stage") == "complete" else 1


def execute_models(plan, panels, output, cache, secrets_file, *, schedule=None):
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
            report["partial_evaluation"] = evaluate_partial(candidates, plan, output, cache)
            write_json(report_path, report)
        return report
    if sealed:
        return evaluate_frozen(plan, panels, output, cache, report, complete)
    if not candidates:
        report["stage"] = "no_candidates"
        if panels and plan.compare_originals:
            report["behavior_overlap"] = write_behavior_overlap(plan, panels, output, [])
        write_json(report_path, report)
        return report
    publish_stage(frozen, lambda stage: freeze(candidates, stage, cache))
    return evaluate_frozen(plan, panels, output, cache, report, complete)


def evaluate_partial(candidates, plan, output, cache):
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
        publish_stage(dest, lambda stage: compare_developer(frozen, dataset, stage, cache, "", official=True))
        result["developer_comparison"] = (dest / "comparison.json").relative_to(output).as_posix()
    return result


def evaluate_frozen(plan, panels, output, cache, report, complete):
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
        publish_stage(dest, lambda stage: compare_developer(frozen, dataset, stage, cache, "", official=True))
        comparisons = json.loads((dest / "comparison.json").read_text())
        report["developer_status"] = {r["instance"]: r["status"] for r in comparisons}
        complete = complete and all(r["status"] == "evaluated" for r in comparisons)
    from ..review import prepare_packet
    from ..verified import load_public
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

    leakage = audit_experiment(output, cache=cache)
    write_json(output / "leakage-audit.json", leakage)
    report["leakage_audit"] = {"status": leakage["status"], "hits": len(leakage["hits"]),
                              "scanned_files": leakage["scanned_files"],
                              "public_source_matches": len(leakage["public_source_matches"])}
    if leakage["status"] != "clean":
        complete = False
    report["machine_stage"] = "complete" if complete else "complete_with_gaps"
    report["stage"] = (
        "awaiting_review" if report.get("semantic_review", {}).get("status") == "awaiting_review"
        else report["machine_stage"]
    )
    write_json(report_path, report)
    return report
