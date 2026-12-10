"""One reproducible experiment across models, from generation to blinded comparison."""
import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .artifacts import write_json
from .behavior_overlap import write_behavior_overlap
from .case import sha
from .cohort import cohort_directory, retryable_before_generation
from .environments.swebench import require_swebench
from .generation.access_context import DraftAccess
from .generation.prompts import PromptProfile, prompt_manifest
from .observability import recording, span
from .results import compare_models
from .study import compare_developer, freeze, read_frozen
from .verified import DATASET_REVISION, protocol_revision, verified

TokenCeiling = Annotated[int, Field(strict=True, gt=0)] | Literal["catalog"]
# Reasoning effort, named as in the provider catalogs and OpenHands:
# "default" sends no override (the model's own default), "none"/"off" is no
# thinking. Any other single token is a per-model effort name (minimal, low,
# ultra, max, ...); Provider.load validates it against that model's catalog.
Effort = Annotated[str, Field(min_length=1)]


class WriterSettings(BaseModel):
    """Pinned transport settings take precedence over the worker environment.

    Defaults are deliberately uncapped and provider-default: token ceilings
    are "catalog" and effort is "default" (no override sent) unless a
    manifest explicitly pins an effort level. The legacy writer_thinking
    field ("default"/"disabled") is still accepted for older manifests.
    """
    model_config = ConfigDict(extra="forbid")
    writer_thinking: Literal["default", "disabled"] | None = None
    effort: Effort = "default"
    input_cap: TokenCeiling = "catalog"
    output_cap: TokenCeiling = "catalog"
    request_timeout_seconds: Annotated[int, Field(strict=True, gt=0)] | None = None

    @field_validator("effort")
    @classmethod
    def _effort_token(cls, value):
        token = value.strip()
        if not token or any(ch.isspace() for ch in token):
            raise ValueError("effort must be a single token")
        return token

    @model_validator(mode="after")
    def check_effort(self):
        if self.writer_thinking == "disabled" and self.effort.strip().lower() not in {"default", "none", "off"}:
            raise ValueError("effort conflicts with disabled writer thinking")
        return self


class ModelRun(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    label: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    model: str = Field(min_length=1)
    budget_usd: float = Field(gt=0)
    writer_settings: WriterSettings | None = None


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    version: Literal[1]
    instances: list[str] = Field(min_length=1)
    models: list[ModelRun] = Field(min_length=1)
    judge: bool = False
    refinement_protocol: Literal["legacy", "matched", "probe", "repair_probe", "contract", "historical", "hardening"] = "legacy"
    calls_per_stage: Annotated[int, Field(strict=True, ge=2)] | None = None
    contrast: Literal["off", "condition", "disagreement"] = "disagreement"
    image_source: Literal["published", "build"] = "published"
    image_policy: Literal["missing", "cached"] = "missing"
    compare_originals: bool = True
    evidence_router: str | None = Field(default=None, min_length=1, max_length=160)
    base_examples: bool = True
    draft_access_context: DraftAccess = False
    feedback_policy: Literal["structured"] | None = None
    prompt_profile: PromptProfile = "testing"
    panels: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_inputs(self):
        if self.calls_per_stage is not None and self.refinement_protocol == "legacy" and not self.judge:
            raise ValueError("calls_per_stage applies to matched runs with a reviewer or refinement protocol")
        if self.refinement_protocol in {"probe", "repair_probe", "contract", "historical", "hardening"} and not self.judge:
            raise ValueError("Reviewer protocols require judge = true")
        if self.draft_access_context and not self.base_examples:
            raise ValueError("Draft access context requires base examples")
        if self.evidence_router and not self.base_examples:
            raise ValueError("Evidence routing requires base examples")
        for values in (self.instances, self.panels, [m.label for m in self.models], [m.model for m in self.models]):
            if len(set(values)) != len(values):
                raise ValueError("Instances, model IDs, labels and panel paths must be unique")
        if any(not v or v in {".", ".."} or Path(v).name != v for v in self.instances):
            raise ValueError("Invalid instance ID")
        return self


def load_experiment(path):
    plan = Experiment.model_validate(tomllib.loads(path.read_text()))
    panels = {}
    manifest = plan.model_dump(exclude_none=True)
    if plan.refinement_protocol == "legacy":
        manifest.pop("refinement_protocol")
    if not plan.draft_access_context:
        manifest.pop("draft_access_context")
    manifest["prompts"] = prompt_manifest(plan.prompt_profile, plan.refinement_protocol, plan.judge,
                                          draft_access_context=plan.draft_access_context)
    for name in plan.panels:
        panel = (path.parent / name).resolve()
        raw = panel.read_bytes()
        instance = json.loads(raw)["instance"]
        if instance not in plan.instances or instance in panels:
            raise ValueError("Each panel must target a distinct instance in the experiment")
        panels[instance] = (panel, sha(raw))
    revision = protocol_revision(plan.refinement_protocol, any(m.writer_settings for m in plan.models))
    manifest.update(protocol_revision=revision, dataset_revision=DATASET_REVISION, panel_hashes={i: v[1] for i, v in panels.items()},
                    maximum_estimated_budget_usd=sum(m.budget_usd for m in plan.models))
    return plan, panels, manifest


def publish_stage(target, build):
    if target.exists():
        return
    with TemporaryDirectory(dir=target.parent, prefix=".stage-") as tmp:
        staged = Path(tmp) / "output"
        panel = target.parent.name == "panels"
        with span("postfreeze.panel" if panel else "artifact." + target.name, instance=target.name if panel else None):
            build(staged)
        staged.rename(target)


def run_experiment(path, output, cache, secrets_file, resume):
    plan, panels, manifest = load_experiment(path)
    require_swebench()
    output = output.resolve()
    with cohort_directory(output, resume, "experiment.json"):
        manifest_path = output / "experiment.json"
        if resume and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Experiment configuration differs from the original run")
        if not resume:
            write_json(manifest_path, manifest)
        with recording(output, resumed=resume, assigned=len(plan.instances)) as trace:
            result = execute_models(plan, panels, output, cache, secrets_file)
            trace["outcome"] = result["stage"]
            return 0 if result.get("machine_stage") == "complete" else 1


def execute_models(plan, panels, output, cache, secrets_file):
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
        args = SimpleNamespace(instances=plan.instances, cache=cache, model=model.model, control=None,
            calls_per_stage=plan.calls_per_stage, judge=plan.judge, refinement_protocol=plan.refinement_protocol, contrast=plan.contrast != "off", contrast_mode=plan.contrast, base_examples=plan.base_examples,
            prompt_profile=plan.prompt_profile, evidence_router=plan.evidence_router,
            draft_access_context=plan.draft_access_context, feedback_policy=plan.feedback_policy, generate=True, pull=False,
            image_source=plan.image_source, image_policy=plan.image_policy, image_pins=output / "images.json",
            writer_settings=model.writer_settings.model_dump(exclude_none=True) if model.writer_settings else None,
            secrets_file=secrets_file, budget_usd=model.budget_usd, resume=(destination / "cohort.json").exists())
        with span("model.cohort", model=model.model) as fields:
            if not sealed:
                verified(args, destination)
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
    from .review import prepare_packet
    from .verified import load_public
    review = output / "review"
    def review_stage(stage):
        public = load_public(cache, plan.instances)
        prepare_packet(frozen, public, comparisons, stage)
    publish_stage(review, review_stage)
    packet = json.loads((review / "packet.json").read_text())
    report["semantic_review"] = {"status": "awaiting_review" if packet["items"] else "no_eligible_items",
                                 "items": len(packet["items"]), "packet": "review/packet.json"}
    write_json(report_path, report)
    from .discrimination import discriminate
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
    from .leakage import audit_experiment

    leakage = audit_experiment(output)
    write_json(output / "leakage-audit.json", leakage)
    report["leakage_audit"] = {"status": leakage["status"], "hits": len(leakage["hits"]),
                              "scanned_files": leakage["scanned_files"]}
    if leakage["status"] != "clean":
        complete = False
    report["machine_stage"] = "complete" if complete else "complete_with_gaps"
    report["stage"] = (
        "awaiting_review" if report.get("semantic_review", {}).get("status") == "awaiting_review"
        else report["machine_stage"]
    )
    write_json(report_path, report)
    return report
