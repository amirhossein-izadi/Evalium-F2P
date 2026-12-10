"""Public interface for benchmark reports and comparisons."""

from ..artifacts import write_json
from .cohort import (
    REPRODUCTION_EVIDENCE,
    action_census,
    historical_reproduction,
    summarize,
)
from .comparison import compare_models
from .metrics import (
    SCOPES,
    marginal_credit,
    paired_flip_statistics,
    paired_scopes,
    reproduction_funnel,
    scope_value,
)

__all__ = [
    "REPRODUCTION_EVIDENCE",
    "SCOPES",
    "action_census",
    "compare_models",
    "historical_reproduction",
    "marginal_credit",
    "paired_flip_statistics",
    "paired_scopes",
    "reproduction_funnel",
    "scope_value",
    "summarize",
    "write_json",
]
