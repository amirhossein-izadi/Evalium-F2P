"""Single-choice strategies and their ordered historical representations."""
from enum import StrEnum


class DesignStrategy(StrEnum):
    STANDARD = "standard"
    ORACLE = "oracle"
    INPUT = "input"
    COMBINED = "combined"
    PRIMARY_FIRST = "primary-case-first"
    CONTRACT_PAIR = "contract-pair"
    COUNTEREXAMPLE = "counterexample-plan"
    ORACLE_DESIGN = "oracle-design"

    @property
    def flags(self):
        return _DESIGN[self]

    @classmethod
    def from_flags(cls, flags):
        selected = _DESIGN_FLAGS.intersection(flags)
        for strategy, options in _DESIGN.items():
            if selected == set(options):
                return strategy
        raise ValueError("Incompatible test design strategies")


_COMBINED = ("input_partition", "oracle_selection")
_DESIGN = {
    DesignStrategy.STANDARD: (),
    DesignStrategy.ORACLE: ("oracle_selection",),
    DesignStrategy.INPUT: ("input_partition",),
    DesignStrategy.COMBINED: _COMBINED,
    DesignStrategy.PRIMARY_FIRST: (*_COMBINED, "primary_case_first"),
    DesignStrategy.CONTRACT_PAIR: ("contract_pair",),
    DesignStrategy.COUNTEREXAMPLE: ("counterexample_plan",),
    DesignStrategy.ORACLE_DESIGN: ("oracle_design",),
}
_DESIGN_FLAGS = frozenset(flag for options in _DESIGN.values() for flag in options)


class RepairStrategy(StrEnum):
    STANDARD = "standard"
    PROGRESS = "progress"
    OBSERVABLE = "observable"
    JOINT = "joint"
    ADAPTIVE = "adaptive-joint"
    BRANCH = "branch"

    @property
    def flags(self):
        return _REPAIR[self]

    @classmethod
    def from_flags(cls, flags):
        # Validation owns the dependency errors and their historical priority.
        if "progress_repair" not in flags:
            return cls.STANDARD
        return next(strategy for strategy in reversed(cls) if not strategy.flags or strategy.flags[-1] in flags)


_OBSERVABLE = ("observable_repair",)
_JOINT = (*_OBSERVABLE, "joint_repair")
_ADAPTIVE = (*_JOINT, "adaptive_joint_repair")
_REPAIR = {
    RepairStrategy.STANDARD: (),
    RepairStrategy.PROGRESS: (),
    RepairStrategy.OBSERVABLE: _OBSERVABLE,
    RepairStrategy.JOINT: _JOINT,
    RepairStrategy.ADAPTIVE: _ADAPTIVE,
    RepairStrategy.BRANCH: (*_ADAPTIVE, "branch_repair"),
}
