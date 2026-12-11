"""Trusted capabilities for test commands in the pinned benchmark recipes."""

COMMAND_FAMILIES = {"pytest": "pytest", "runtests.py": "django", "tox": "tox"}
REPOSITORY_FAMILIES = {("sympy/sympy", "test"): "sympy"}

COMMAND_RUNNERS = {
    "django": {"pass_pattern": r"Ran [1-9]\d* tests?", "trace_inline": True,
               "unittest_search_root": "tests"},
    "sympy": {
        "pass_pattern": r"(?:tests finished:\s*[1-9]\d* passed\b|\b[1-9]\d* passed)",
        "trace_inline": True,
        "inline_flag": "--no-subprocess",
    },
    # Tox must keep its work directory outside the read-only repository.
    "tox": {"pass_pattern": r"[1-9]\d* passed", "env_defaults": {"TOX_WORK_DIR": "/tmp/toxwork"}},
}

FUNCTION_RUNNERS = {
    "sympy": {
        "module_candidates": ("sympy.testing.runtests", "sympy.utilities.runtests"),
        "runner_class": "SymPyTests",
        "search_root": "sympy",
        "test_glob": "test_*.py",
        "flag_env": {"-C": {"SYMPY_USE_CACHE": "no"}, "--no-cache": {"SYMPY_USE_CACHE": "no"}},
        "legacy_selector_key": "sympy_selectors",
    },
}


def panel_function_selectors(panel):
    """Read the common panel field or the spelling in older frozen artifacts."""
    if "function_selectors" in panel:
        return panel["function_selectors"]
    legacy_key = FUNCTION_RUNNERS.get(panel.get("family"), {}).get("legacy_selector_key")
    return panel.get(legacy_key) if legacy_key else None
