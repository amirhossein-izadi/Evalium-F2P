"""A single, predeclared comparison of writing strategies after a shared plan."""
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .profiles.catalog import PLANNED, PROFILES, PhasedWriter
from .profiles.resolve import expand_writer_profile
from .strategies import DesignStrategy


def design_for(name):
    if name in PROFILES:
        flags = PROFILES[name]
        design = DesignStrategy.from_flags(flags)
        if flags != (*PLANNED, *design.flags):
            raise ValueError(f"{name} changes something other than writing strategy")
    else:
        design = DesignStrategy(name)
    if design is DesignStrategy.COUNTEREXAMPLE:
        raise ValueError("This strategy changes the investigation itself")
    return design


class DesignComparison(BaseModel):
    """Writer names are registered recipes or design values, never arbitrary paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    writers: tuple[str, ...] = Field(min_length=2)
    calls_per_stage: int = Field(strict=True, ge=4, default=6)

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate(tomllib.loads(path.read_text()))

    @model_validator(mode="after")
    def distinct_strategies(self):
        if len({design_for(name) for name in self.writers}) != len(self.writers):
            raise ValueError("Choose distinct writing strategies")
        return self

    def execution_order(self, order):
        names = self.writers if order is None else tuple(order)
        if sorted(names) != sorted(self.writers):
            raise ValueError("Provide each design profile exactly once")
        return names

    def settings(self, name=None):
        # The investigation always uses the same neutral policy regardless of order.
        design = design_for(name) if name is not None else DesignStrategy.STANDARD
        writer = PhasedWriter(profile="plan-then-write-v1", design=design)
        return expand_writer_profile({"writer": writer, "calls_per_stage": self.calls_per_stage})
