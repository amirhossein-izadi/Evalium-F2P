"""Validate the experiment plan and fingerprint its reproducibility inputs."""

import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..case import sha
from ..cohort import EVIDENCE_SCHEMA, protocol_revision
from ..environments.build_inputs import lock_identity
from ..environments.verified import DATASET_REVISION
from ..generation.access_context import DraftAccess
from ..generation.interventions import WriterIntervention, validate_draft_policy
from ..generation.prompts import PromptProfile, prompt_manifest

TokenCeiling = Annotated[int, Field(strict=True, gt=0)] | Literal["catalog"]
# Reasoning effort, named as in the provider catalogs and OpenHands:
# "default" sends no override (the model's own default), "none"/"off" is no
# thinking. Except for "lowest_supported", other tokens are per-model names (minimal, low,
# ultra, max, ...); Provider.load validates it against that model's catalog.
Effort = Annotated[str, Field(min_length=1)]


class WriterSettings(BaseModel):
    """Pinned transport settings take precedence over the worker environment.

    Defaults are deliberately uncapped and provider-default: token ceilings
    are "catalog" and effort is "default" (no override sent) unless a
    manifest explicitly pins an effort level. The legacy writer_thinking
    field ("default"/"disabled") is still accepted for older manifests.
    "lowest_supported" selects minimal or low, never disables reasoning.
    """
    model_config = ConfigDict(extra="forbid")
    writer_thinking: Literal["default", "disabled"] | None = None
    effort: Effort = "default"
    compact_at_percent: Annotated[int, Field(strict=True, ge=1, le=100)] | None = None
    input_cap: TokenCeiling = "catalog"
    output_cap: TokenCeiling = "catalog"
    request_timeout_seconds: Annotated[int, Field(strict=True, gt=0)] | None = None
    single_tool_choice: Literal["auto"] | None = None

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


class SemanticJudge(BaseModel):
    """A post-freeze blind semantic judge, configured before generation so the
    runner can score frozen candidates without operator intervention."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    label: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    reviewer: str = Field(min_length=1, max_length=120)
    model: str = Field(min_length=1)
    budget_usd: float = Field(gt=0)
    settings: WriterSettings | None = None
    forecast: bool | None = None
    tool_choice: Literal["forced", "auto"] = "forced"


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    version: Literal[1]
    instances: list[str] = Field(min_length=1)
    models: list[ModelRun] = Field(min_length=1)
    judge: bool = False
    refinement_protocol: Literal["legacy", "matched", "probe", "repair_probe", "contract", "historical", "hardening"] = "legacy"
    sandbox_timeout_seconds: Annotated[int, Field(strict=True, gt=0)] | None = None
    calls_per_stage: Annotated[int, Field(strict=True, ge=2)] | None = None
    contrast: Literal["off", "condition", "disagreement"] = "disagreement"
    image_source: Literal["published", "build"] = "published"
    image_policy: Literal["missing", "cached"] = "missing"
    compare_originals: bool = True
    evidence_router: str | None = Field(default=None, min_length=1, max_length=160)
    base_examples: bool = True
    draft_access_context: DraftAccess = False
    feedback_policy: Literal["structured"] | None = None
    writer_interventions: list[WriterIntervention] = Field(default_factory=list)
    prompt_profile: PromptProfile = "testing"
    panels: list[str] = Field(default_factory=list)
    semantic_judges: list[SemanticJudge] = Field(default_factory=list)
    semantic_aggregation: Literal["unanimous", "majority"] = "unanimous"

    @model_validator(mode="before")
    @classmethod
    def expand_writer_profile(cls, data):
        """Resolve the optional shorthand before hashing, budgeting or resuming."""
        if not isinstance(data, dict) or "writer_profile" not in data:
            return data
        settings = dict(data)
        if settings.pop("writer_profile") != "fixed-joint-v1":
            raise ValueError("Unknown writer_profile (expected fixed-joint-v1)")
        # Reserve room for the initial draft and two repairs by default.
        # Existing manifests keep their own dispatch policy.
        settings.setdefault("calls_per_stage", 3)
        fixed = {
            "refinement_protocol": "matched",
            "draft_access_context": "grounded_v3",
            "feedback_policy": "structured",
            "contrast": "off",
            "judge": False,
            "writer_interventions": [
                "draft_quality", "recover_submissions", "api_contracts", "single_submission",
                "failure_repair", "iterative_repair", "progress_repair", "deduplicate_submissions",
                "observable_repair", "joint_repair",
            ],
        }
        for key, value in fixed.items():
            if key in settings and settings[key] != value:
                raise ValueError(f"writer_profile fixed-joint-v1 conflicts with {key}")
        return {**settings, **fixed}

    @model_validator(mode="after")
    def check_inputs(self):
        validate_draft_policy(self.writer_interventions, self.draft_access_context, self.calls_per_stage)
        if self.writer_interventions:
            from ..benchmark import generation_arms

            generation_arms(contrast=self.contrast != "off", judge=self.judge,
                            refinement_protocol=self.refinement_protocol, writer_interventions=self.writer_interventions)
        if "explore_draft" in self.writer_interventions and self.calls_per_stage == 2:
            raise ValueError("explore_draft requires at least three calls per stage")
        if self.calls_per_stage is not None and self.refinement_protocol == "legacy" and not self.judge:
            raise ValueError("calls_per_stage applies to matched runs with a reviewer or refinement protocol")
        requires_judge = self.refinement_protocol in {"probe", "repair_probe", "contract", "historical", "hardening"}
        if requires_judge and not self.judge and "writer_hardening" not in self.writer_interventions:
            raise ValueError("Reviewer protocols require judge = true")
        if self.draft_access_context and not self.base_examples:
            raise ValueError("Draft access context requires base examples")
        if self.evidence_router and not self.base_examples:
            raise ValueError("Evidence routing requires base examples")
        if len(set(self.writer_interventions)) != len(self.writer_interventions):
            raise ValueError("Writer interventions must be unique")
        for values in (self.instances, self.panels, [m.label for m in self.models], [m.model for m in self.models],
                       [j.label for j in self.semantic_judges], [j.reviewer.strip() for j in self.semantic_judges]):
            if len(set(values)) != len(values):
                raise ValueError("Instances, model IDs, labels, reviewers and panel paths must be unique")
        if len(self.semantic_judges) > 5:
            raise ValueError("At most five semantic judges may be configured")
        if any(not j.reviewer.strip() for j in self.semantic_judges):
            raise ValueError("Semantic judge reviewer must be non-empty")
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
    if not plan.writer_interventions:
        manifest.pop("writer_interventions")
    if not plan.semantic_judges:
        manifest.pop("semantic_judges")
        manifest.pop("semantic_aggregation", None)
    manifest["prompts"] = prompt_manifest(
        plan.prompt_profile, plan.refinement_protocol, plan.judge,
        draft_access_context=plan.draft_access_context, writer_interventions=plan.writer_interventions,
        semantic_judge=bool(plan.semantic_judges), forecast=any(j.forecast for j in plan.semantic_judges),
    )
    for name in plan.panels:
        panel = (path.parent / name).resolve()
        raw = panel.read_bytes()
        instance = json.loads(raw)["instance"]
        if instance not in plan.instances or instance in panels:
            raise ValueError("Each panel must target a distinct instance in the experiment")
        panels[instance] = (panel, sha(raw))
    revision = protocol_revision(plan.refinement_protocol, any(m.writer_settings for m in plan.models))
    manifest.update(
        **lock_identity(),
        protocol_revision=revision,
        evidence_schema=EVIDENCE_SCHEMA,
        dataset_revision=DATASET_REVISION,
        panel_hashes={instance: value[1] for instance, value in panels.items()},
        maximum_estimated_budget_usd=sum(model.budget_usd for model in plan.models)
        + sum(judge.budget_usd for judge in plan.semantic_judges),
    )
    return plan, panels, manifest
