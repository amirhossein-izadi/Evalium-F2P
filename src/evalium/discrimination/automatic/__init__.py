"""Automatically propose and validate held-out discrimination panels."""

from .agreement import comparison
from .proposals import build_panel
from .runner import automatic_panel, validate_automatic_panel

__all__ = ["automatic_panel", "build_panel", "comparison", "validate_automatic_panel"]
