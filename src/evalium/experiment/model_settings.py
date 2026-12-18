"""Transport settings and budgets for writers and post-freeze judges."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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
