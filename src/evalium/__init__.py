"""Evalium public package. Historical module names are resolved only on demand."""
from pathlib import Path as _Path

# Search the real package first. Only pre-migration imports use these aliases.
__path__.append(str(_Path(__file__).with_name("_compat")))
