"""Validate the SWE-bench interfaces used by the Verified runner."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

SUPPORTED_VERSION = "4.1.0"
_INSTALL = "Run uv sync --locked --extra verified in the Evalium worker checkout."
_INTERFACES = {
    "swebench.harness.constants": ("MAP_REPO_VERSION_TO_SPECS",),
    "swebench.harness.test_spec.test_spec": ("TestSpec", "make_test_spec"),
    "swebench.harness.docker_build": ("build_instance_images",),
}


class IncompatibleSWEBench(ValueError):
    """The installed worker cannot provision Verified environments."""


def require_swebench():
    try:
        installed = version("swebench")
    except PackageNotFoundError as exc:
        raise IncompatibleSWEBench(f"SWE-bench is not installed. Expected {SUPPORTED_VERSION}. {_INSTALL}") from exc
    if installed != SUPPORTED_VERSION:
        raise IncompatibleSWEBench(
            f"Incompatible SWE-bench version {installed}. Evalium requires {SUPPORTED_VERSION}. {_INSTALL}"
        )
    for path, names in _INTERFACES.items():
        try:
            module = import_module(path)
        except ImportError as exc:
            raise IncompatibleSWEBench(f"SWE-bench {installed} cannot import {path}. {_INSTALL}") from exc
        for name in names:
            if not hasattr(module, name):
                raise IncompatibleSWEBench(f"SWE-bench {installed} is missing {path}.{name}. {_INSTALL}")
    return installed
