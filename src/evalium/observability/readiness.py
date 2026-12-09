"""Read-only preflight of the worker host, without fetching a PR or using a model."""
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import subprocess
import sys


def readiness(cache):
    cache_disk = Path(cache).resolve()
    while not cache_disk.exists():
        cache_disk = cache_disk.parent
    data = {"python": sys.version.split()[0], "docker": {}, "packages": {},
            "git": bool(shutil.which("git")), "uv": bool(shutil.which("uv")),
            "cache_disk_free_bytes": shutil.disk_usage(cache_disk).free}
    for package in ("openhands-sdk", "swebench", "pyarrow"):
        try:
            data["packages"][package] = version(package)
        except PackageNotFoundError:
            data["packages"][package] = None
    if shutil.which("docker"):
        try:
            probe = subprocess.run(["docker", "info", "--format", "{{json .}}"], capture_output=True, timeout=8)
            if probe.returncode == 0:
                info = json.loads(probe.stdout)
                data["docker"] = {k: info.get(k) for k in ("OSType", "Architecture", "ServerVersion", "NCPU", "MemTotal")}
            else:
                data["docker"]["error"] = "daemon_unavailable"
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            data["docker"]["error"] = type(exc).__name__
    else:
        data["docker"]["error"] = "cli_missing"
    data["ready_for_native_amd64"] = bool(sys.version_info[:2] == (3, 12) and data["git"] and data["uv"]
        and all(data["packages"].values()) and data["docker"].get("OSType") == "linux"
        and data["docker"].get("Architecture") in {"x86_64", "amd64"})
    return data
