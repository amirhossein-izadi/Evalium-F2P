"""Map published intervention names once at the shared-draft boundary."""
from dataclasses import dataclass, fields

from ...config.strategies import RepairStrategy


@dataclass(frozen=True)
class _RepairOptions:
    api_contracts: bool = False
    failure_repair: bool = False
    iterative: bool = False
    prerequisites: bool = False
    setup_probe: bool = False
    progress: bool = False
    teardown: bool = False
    retain_trigger: bool = False
    scoped_oracle: bool = False

    @classmethod
    def _options(cls, flags):
        aliases = {
            "iterative": "iterative_repair",
            "prerequisites": "prerequisite_checks",
            "progress": "progress_repair",
            "teardown": "restore_teardown",
        }
        return {f.name: aliases.get(f.name, f.name) in flags for f in fields(cls) if f.name != "strategy"}


@dataclass(frozen=True)
class RuntimeRepair(_RepairOptions):
    """The validated pipeline stores one strategy, including its implied capabilities."""
    strategy: RepairStrategy = RepairStrategy.STANDARD

    @classmethod
    def from_flags(cls, flags):
        return cls(**cls._options(flags), strategy=RepairStrategy.from_flags(flags))

    @property
    def observable_repair(self):
        return "observable_repair" in self.strategy.flags

    @property
    def joint_repair(self):
        return "joint_repair" in self.strategy.flags

    @property
    def adaptive_joint_repair(self):
        return self.strategy in (RepairStrategy.ADAPTIVE, RepairStrategy.BRANCH)

    @property
    def branch_repair(self):
        return self.strategy is RepairStrategy.BRANCH

    @property
    def fixed_joint(self):
        return self.strategy is RepairStrategy.JOINT


@dataclass(frozen=True)
class RepairPolicy(_RepairOptions):
    """Compatibility adapter for historical scripts passing independent switches."""
    observable_repair: bool = False
    joint_repair: bool = False
    adaptive_joint_repair: bool = False
    branch_repair: bool = False

    @classmethod
    def from_flags(cls, flags):
        return cls(**cls._options(flags))

    @property
    def fixed_joint(self):
        return self.joint_repair and not self.adaptive_joint_repair
