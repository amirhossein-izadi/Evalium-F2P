"""Pressure-based eviction of recoverable official images in a shared Evalium cache."""

from contextlib import contextmanager
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess

from .. import images
from ..artifacts import write_json
from ..cache import file_lock
from ..case import sha
from .mirror import is_sha256, official_repositories

_LOG = logging.getLogger(__name__)
_OFFICIAL = re.compile(r"swebench/sweb\.eval\.x86_64\.[a-z0-9_.-]+_1776_[a-z0-9_.-]+:latest")
_ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError)


def _docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          timeout=20, check=True).stdout.strip()


def _local_root():
    # Never apply client disk pressure to a different daemon or a Docker Desktop VM.
    if os.environ.get("DOCKER_HOST") or os.environ.get("DOCKER_CONTEXT"):
        return None
    if _docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}") != "unix:///var/run/docker.sock":
        return None
    root = Path(_docker("info", "--format", "{{.DockerRootDir}}"))
    if root.is_absolute() and root.is_dir() and Path("/var/run/docker.sock").is_socket():
        return root
    return None


def _register(directory, image, policy):
    """A cache hit may refresh our receipt, but never adopts an external image."""
    if (not is_sha256(image.image_id) or not is_sha256(image.manifest_digest)
            or image.mirror_reference or not _OFFICIAL.fullmatch(image.reference)):
        return
    path = directory / (sha(image.reference.encode()) + ".json")
    receipt = dict(reference=image.reference, image_id=image.image_id, digest=image.manifest_digest)
    try:
        with file_lock(path.with_suffix(".write")):
            if image.action == "cache_hit":
                if path.exists() and json.loads(path.read_bytes()) == receipt:
                    path.touch()
            elif policy == "missing" and image.action in {"pulled", "restored_published"}:
                write_json(path, receipt)
    except _ERRORS as exc:
        _LOG.warning("Image cache receipt unavailable: %s", exc)


def _evict(path):
    # Keep the lease while checking registry availability and daemon state.
    with path.with_suffix(".lease").open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        row = json.loads(path.read_bytes())
        if not isinstance(row, dict):
            return
        ref, key, digest = (row.get(k) for k in ("reference", "image_id", "digest"))
        if (not isinstance(ref, str) or not _OFFICIAL.fullmatch(ref) or sha(ref.encode()) != path.stem
                or not is_sha256(key) or not is_sha256(digest)):
            return
        item = images.inspect(key)
        if not item:
            path.unlink(missing_ok=True)
            return
        repos = official_repositories(ref)
        tags, digests = set(item.get("RepoTags") or ()), set(item.get("RepoDigests") or ())
        # Docker's containerd store can also list the immutable ref in RepoTags.
        official = {f"{r}@{digest}" for r in repos}
        if (item.get("Id") != key or not digests or not digests <= official
                or not tags <= official | {f"{r}:latest" for r in repos}):
            return
        if _docker("ps", "-aq", "--filter", f"ancestor={key}"):
            return
        manifest = json.loads(_docker("manifest", "inspect", f"{ref.removesuffix(':latest')}@{digest}"))
        if not isinstance(manifest, dict) or manifest.get("schemaVersion") != 2:
            return
        _docker("image", "rm", "--no-prune", key)
        path.unlink(missing_ok=True)
        _LOG.info("Evicted idle image %s (%s, %s)", ref, key, digest)


def _trim(directory, reserve):
    try:
        root = _local_root()
        if root is None:
            return
        if shutil.disk_usage(root).free >= reserve:
            return True
        with file_lock(directory / "trim.lock"):
            if shutil.disk_usage(root).free >= reserve:
                return
            # Leave headroom for concurrent pulls instead of thrashing at the threshold.
            for path in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
                if shutil.disk_usage(root).free >= reserve * 3 // 2:
                    break
                try:
                    _evict(path)
                except subprocess.SubprocessError as exc:
                    # A registry outage must not cause one timeout per cached image.
                    _LOG.warning("Stopping image maintenance after Docker error: %s", exc)
                    return
                except _ERRORS as exc:
                    _LOG.warning("Skipping image cache entry %s: %s", path.name, exc)
            if shutil.disk_usage(root).free < reserve:
                _LOG.warning("Docker free space below reserve; no more eligible idle images")
    except _ERRORS as exc:
        _LOG.warning("Skipping image cache maintenance: %s", exc)


@contextmanager
def image_lease(cache, reference, source, policy):
    """Protect between-container gaps too, including offline/cached-only replays."""
    if source != "published" or not _OFFICIAL.fullmatch(reference):
        yield lambda image: None
        return
    value = os.environ.get("EVALIUM_IMAGE_MIN_FREE_GIB", "16")
    if not value.isdecimal():
        raise ValueError("EVALIUM_IMAGE_MIN_FREE_GIB must be a non-negative integer")
    reserve = int(value) * 2**30
    directory = cache / "images" / "managed"
    directory.mkdir(parents=True, exist_ok=True)
    manage = reserve and policy in {"missing", "refresh"} and not os.environ.get("EVALIUM_IMAGE_MIRROR")

    def register(image):
        if reserve:
            _register(directory, image, policy)
        # A group of simultaneous pulls can cross the threshold together.
        if recheck and image.action in {"pulled", "restored_published"}:
            _trim(directory, reserve)

    with (directory / (sha(reference.encode()) + ".lease")).open("a+b") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        recheck = manage and _trim(directory, reserve)
        yield register
