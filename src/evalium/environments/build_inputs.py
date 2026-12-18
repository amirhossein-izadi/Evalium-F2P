"""Prepare build-only dependencies outside the offline build sandbox.

Optional trusted EVALIUM_BUILD_DEPS_FILE (JSON), indexed by repository slug:
{"org/project": {"wheels/tool-1.0-py3-none-any.whl":
    {"url": "https://.../tool.whl", "sha256": "<64 lowercase hex>"}}}
For content-addressed source downloads use "cache/<namespace>/<sha256>".
Never obtain URLs, install commands or wheel names from a benchmark checkout.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from ..cache import materialize
from ..repository.case import fetch
from ..artifacts import sha
from .project_config import _read


def build_lock():
    source = os.environ.get("EVALIUM_BUILD_DEPS_FILE")
    if not source:
        return {}
    try:
        lock = json.loads(Path(source).read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot load EVALIUM_BUILD_DEPS_FILE") from exc
    if not isinstance(lock, dict):
        raise ValueError("Expected a JSON object in EVALIUM_BUILD_DEPS_FILE")
    for entries in lock.values():
        if not isinstance(entries, dict):
            raise ValueError("Build inputs must be indexed by destination")
        for dest, spec in entries.items():
            if not isinstance(spec, dict) or set(spec) != {"url", "sha256"}:
                raise ValueError("Each build input requires a URL and SHA-256")
            url, checksum = spec["url"], spec["sha256"]
            if (not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum)
                    or not isinstance(url, str) or urlsplit(url).scheme != "https"
                    or not urlsplit(url).hostname or urlsplit(url).username is not None):
                raise ValueError("Build inputs require HTTPS and a pinned SHA-256")
            if not (re.fullmatch(r"wheels/[\w][\w.+-]*\.whl", dest, re.ASCII)
                    or re.fullmatch(r"cache/[\w][\w.-]*/" + checksum, dest, re.ASCII)):
                raise ValueError("Expected a build wheel or a content-addressed cache path")
    return lock


def lock_identity():
    lock = build_lock()
    return {"build_inputs_sha256": sha(json.dumps(lock, sort_keys=True).encode())} if lock else {}


# Only stdlib code runs in this separate image reader. No checkout mount,
# setup.py, site hooks, arbitrary cache paths or model credentials.
_LIST = """
import json, pathlib, re, sys
root = pathlib.Path('/root/.cache') / sys.argv[1]
print(json.dumps(sorted(p.name for p in root.glob('*')
                        if re.fullmatch('[0-9a-f]{64}', p.name) and p.is_file() and p.resolve() == p)))
"""
_COPY = """
import pathlib, shutil, sys
p = pathlib.Path('/root/.cache') / sys.argv[1] / sys.argv[2]
if p.resolve() != p or not p.is_file():
    raise ValueError('Invalid build cache entry')
with p.open('rb') as f:
    shutil.copyfileobj(f, sys.stdout.buffer)
"""


def _image_cache(cache, image_run, image, python, package, base):
    namespace = Path(package).name
    checksums = set()
    for name in ("setup.py", "setupext.py", "pyproject.toml", "setup.cfg"):
        checksums.update(re.findall(r"\b[0-9a-f]{64}\b", _read(base, name)))
    if not checksums:
        return
    command = (image, python, "-I", "-S", "-c")
    names = image_run(*command, _LIST, namespace, capture_output=True, text=True).stdout
    for checksum in sorted(checksums.intersection(json.loads(names))):
        def export(stream, checksum=checksum):
            image_run(*command, _COPY, namespace, checksum, stdout=stream, stderr=subprocess.PIPE)

        file, _ = materialize(cache / checksum, export, expected=checksum)
        yield f"cache/{namespace}/{checksum}", file


@contextmanager
def build_inputs(cache, image_run, image, python, package, base, locked):
    cache = cache / "build-inputs"
    files = dict(_image_cache(cache, image_run, image, python, package, base))
    for dest, pin in locked.items():
        if dest not in files:
            files[dest] = fetch(cache, pin["sha256"], pin["url"], pin["sha256"])
    if not files:
        yield ()
        return
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dest, file in files.items():
            target = root / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
            target.chmod(0o444)
        for directory in [root, *(p for p in root.rglob("*") if p.is_dir())]:
            directory.chmod(0o755)
        yield ((root, "/build-inputs"),)
