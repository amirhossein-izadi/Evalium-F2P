"""Plan optional prefix sharing within one matched comparison on one instance."""
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter, model_validator

from ..generation.context.access_context import DraftAccess
from ..generation.prompts import PromptProfile
from .arms import generation_arms, validate_trial
from .profiles.resolve import expand_writer_profile
from .writer import WriterIntervention, validate_draft_policy, validate_exploration_budget

Label = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,62}$")]
Calls = Annotated[int, Field(strict=True, ge=2)]
Boundary = Literal["context", "plan", "draft", "repair"]
STAGES = ("context", "plan", "draft", "repair")
_FLAGS = TypeAdapter(tuple[WriterIntervention, ...])

# Only defer options proven to have no effect on earlier stages. A new flag
# automatically separates model sessions until its first consumer is known.
_WRITING = {"input_partition", "oracle_selection", "primary_case_first", "contract_pair",
            "oracle_design", "negative_contract", "scoped_oracle", "open_writing"}
_REPAIR = {"observable_repair", "joint_repair", "adaptive_joint_repair", "branch_repair",
           "stable_repair", "setup_probe", "prerequisite_checks", "retain_trigger", "restore_teardown"}
_REFINEMENT = {"focused_refinement", "final_submission", "deduplicate_submissions",
               "coverage_context", "paired_focus", "paired_refinement", "scenario_extension", "preserve_on_gain"}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Sharing(_Frozen):
    members: tuple[Label, ...] = Field(min_length=2)
    through: Boundary


class Variant(_Frozen):
    """A normalized matched writer. Provider names refer to immutable bindings for this run."""
    label: Label
    provider: Label = "default"
    calls_per_stage: Calls = 6
    writer_interventions: tuple[WriterIntervention, ...]
    draft_access_context: DraftAccess = "grounded_v3"
    base_examples: StrictBool = True
    feedback_policy: Literal["structured"] | None = "structured"
    prompt_profile: PromptProfile = "testing"
    arms: tuple[Label, ...] = ("guided",)

    @model_validator(mode="before")
    @classmethod
    def resolve(cls, data):
        if isinstance(data, dict) and ("writer" in data or "writer_profile" in data):
            if "writer_interventions" in data:
                raise ValueError("Choose one writer profile, structured writer or explicit flags")
            data = expand_writer_profile(data)
            enable = _FLAGS.validate_python(data.pop("enable_flags", ()))
            disable = _FLAGS.validate_python(data.pop("disable_flags", ()))
            base = data["writer_interventions"]
            if (len(set(enable + disable)) != len(enable + disable)
                    or set(enable).intersection(base) or not set(disable) <= set(base)):
                raise ValueError("Flag overrides must change the profile exactly once per flag")
            data["writer_interventions"] = [flag for flag in base if flag not in disable] + list(enable)
            # Profile expansion already checks these fixed matched settings.
            for field in ("judge", "contrast", "refinement_protocol"):
                data.pop(field)
        return data

    @model_validator(mode="after")
    def check(self):
        flags = self.writer_interventions
        if len(set(flags)) != len(flags):
            raise ValueError("Duplicate writer flag")
        if self.draft_access_context and not self.base_examples:
            raise ValueError("Draft access requires base examples")
        validate_draft_policy(flags, self.draft_access_context, self.calls_per_stage)
        validate_exploration_budget(flags, self.calls_per_stage)
        allowed = generation_arms(refinement_protocol="matched", writer_interventions=flags)
        if not self.arms or len(set(self.arms)) != len(self.arms) or not set(self.arms) <= set(allowed):
            raise ValueError("Invalid matched refinement arms")
        validate_trial(flags, "matched", self.arms)
        return self

    def keys(self):
        flags = set(self.writer_interventions)
        yield "context", (self.base_examples, self.draft_access_context, "traced_setup" in flags)
        session = (self.provider, self.calls_per_stage, self.prompt_profile, self.feedback_policy)
        repair = flags - _REFINEMENT
        writing = repair - _REPAIR
        if "phased_draft" in flags:
            yield "plan", (*session, frozenset(writing - _WRITING))
        yield "draft", (*session, frozenset(writing))
        yield "repair", frozenset(repair)


class WriterMatrix(_Frozen):
    """False isolates every row. True shares compatible prefixes. Lists grant narrower permissions."""
    version: Literal[2] = 2
    variants: tuple[Variant, ...] = Field(min_length=2)
    reuse_common_stages: StrictBool | tuple[Sharing, ...] = False

    @model_validator(mode="before")
    @classmethod
    def common_budget(cls, data):
        if not isinstance(data, dict) or "calls_per_stage" not in data:
            return data
        data = dict(data)
        limit = data.pop("calls_per_stage")
        variants = []
        if not isinstance(data.get("variants"), (list, tuple)):
            raise ValueError("Specify a list of variants")
        for v in data["variants"]:
            if isinstance(v, Variant):
                v = v.model_dump()
            if not isinstance(v, dict) or ("calls_per_stage" in v and v["calls_per_stage"] != limit):
                raise ValueError("Variant conflicts with the shared dispatch ceiling")
            variants.append({**v, "calls_per_stage": limit})
        return {**data, "variants": variants}

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate(tomllib.loads(path.read_text()))

    @model_validator(mode="after")
    def validate_groups(self):
        labels = {row.label for row in self.variants}
        if len({s.casefold() for s in labels}) != len(self.variants):
            raise ValueError("Comparison labels must be unique even on case-insensitive filesystems")
        seen = []
        for rule in self.rules():
            group = set(rule.members)
            if not group <= labels or len(group) != len(rule.members):
                raise ValueError("Sharing members must be unique declared labels")
            for other, depth in seen:
                if group & other and not (
                    group < other and STAGES.index(rule.through) > depth
                    or group > other and STAGES.index(rule.through) < depth
                ):
                    raise ValueError("Overlapping sharing groups must nest, with smaller groups sharing further")
            seen.append((group, STAGES.index(rule.through)))
        return self

    def rules(self):
        if self.reuse_common_stages is True:
            return (Sharing(members=tuple(v.label for v in self.variants), through="repair"),)
        return self.reuse_common_stages or ()

    def explain(self, order=None):
        """Map each stage to its first physical producer. Paths never rejoin after splitting."""
        rows = {v.label: v for v in self.variants}
        names = tuple(rows if order is None else order)
        if sorted(names) != sorted(rows):
            raise ValueError("Specify each comparison label exactly once")
        owners, result = {}, {}
        rules = sorted(self.rules(), key=lambda rule: -len(rule.members))
        for label in names:
            path = result[label] = {}
            parent = None
            for stage, key in rows[label].keys():
                allowed = next((r.members for r in rules if label in r.members
                                and STAGES.index(stage) <= STAGES.index(r.through)), (label,))
                identity = (stage, allowed, parent, key)
                parent = path[stage] = owners.setdefault(identity, label)
        return result
