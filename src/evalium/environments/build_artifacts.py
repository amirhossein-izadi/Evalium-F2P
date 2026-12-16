"""Materialize only build outputs belonging to the evaluated revision."""
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

from ..cache import digest, materialize
from ..case import sha
from .project_config import native_package

PACKAGES = {"scikit-learn/scikit-learn": "sklearn", "matplotlib/matplotlib": "lib/matplotlib"}
BUILD_MODULES = {"setup.py", "setupext.py", "__init__.py", "_version.py", "_build_utils.py"}
WORKER = Path(__file__).with_name("artifact_worker.py")


def _overlay(archive, snapshot, package):
    paths = []
    with tarfile.open(archive) as bundle:
        for item in bundle:
            relative = PurePosixPath(item.name)
            if (relative.is_absolute() or ".." in relative.parts or not relative.is_relative_to(package)
                    or not item.isfile() or not (relative.suffix == ".so"
                                                  or relative == PurePosixPath(package) / "_version.py")):
                raise ValueError(f"Unexpected build archive entry: {item.name}")
            target = snapshot / relative
            if target.resolve() != target:
                raise ValueError(f"Build artifact would cross a symlink: {item.name}")
            # A rebuild can also enumerate a tracked, identically named file.
            # Archived source always owns those paths.
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(item) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            paths.append(relative)
    return paths


def _reuse_on_head(base, head, patch, package, artifacts):
    changes = subprocess.run(["git", "apply", "--numstat", "-z", "-"], cwd=base,
                             input=patch.encode(), capture_output=True, check=True).stdout
    extensions = {path.with_name(path.name.partition(".")[0] + ".py") for path in artifacts if path.suffix == ".so"}
    for item in changes.split(b"\0"):
        if not item:
            continue
        fields = item.split(b"\t", 2)
        if len(fields) != 3 or not fields[2] or b"-" in fields[:2]:
            return False
        path = PurePosixPath(fields[2].decode())
        if (not path.is_relative_to(package) or ".." in path.parts or path.suffix != ".py"
                or path.name in BUILD_MODULES or path in extensions or "_build_utils" in path.parts):
            return False
        before, after = base / path, head / path
        if not (before.is_file() and after.is_file()) or before.is_symlink() or after.is_symlink():
            return False
        if any(b"cython" in p.read_bytes().lower() for p in (before, after)):
            return False
    return bool(changes)


def provision_artifacts(cache, image_run, image, python, repo, revision, base, head, patch):
    package = PACKAGES.get(repo) or native_package(base)
    if package is None:
        return None
    worker = WORKER.read_text()
    def archive(snapshot, source_revision, source_digest):
        key = sha(json.dumps([image, package, source_revision, source_digest, sha(worker.encode())]).encode())

        def export(stream):
            mounts = () if source_revision else ((snapshot, "/build-source"),)
            image_run(image, python, "-c", worker, package, source_revision,
                      mounts=mounts, timeout=900 if mounts else 120, stdout=stream,
                      stderr=subprocess.PIPE)

        return materialize(cache / "build-artifacts" / (key + ".tar"), export)

    def build(snapshot, source_digest):
        try:
            return archive(snapshot, "", source_digest)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode(errors="replace").strip().splitlines()[-1:]
            raise ValueError(f"Build artifacts could not be rebuilt for {repo}: {' '.join(detail)[-300:]}") from exc

    try:
        base_archive, base_hit = archive(base, revision, revision)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 3:
            raise
        base_archive, base_hit = build(base, revision)
        base_source = "revision_build"
    else:
        with tarfile.open(base_archive) as bundle:
            pin = bundle.pax_headers.get("evalium.build_pin")
        base_source = "verified_image" if not pin else f"verified_image_build_pin:{pin}"
    base_paths = _overlay(base_archive, base, package)
    if not any(path.suffix == ".so" for path in base_paths):
        if base_source == "revision_build":
            raise ValueError(f"No native build artifacts produced for {repo}")
        base_archive, base_hit = build(base, revision)
        base_source = "revision_build"
        base_paths = _overlay(base_archive, base, package)
        if not any(path.suffix == ".so" for path in base_paths):
            raise ValueError(f"No native build artifacts produced for {repo}")

    if _reuse_on_head(base, head, patch, package, base_paths):
        head_archive, head_hit, head_source = base_archive, base_hit, base_source
    else:
        head_archive, head_hit = build(head, revision + ":" + sha(patch.encode()))
        head_source = "revision_build"
    head_paths = _overlay(head_archive, head, package)
    if not any(path.suffix == ".so" for path in head_paths):
        raise ValueError(f"No native build artifacts produced for {repo} head")
    return {
        "base": {"source": base_source, "sha256": digest(base_archive), "files": len(base_paths), "cache_hit": base_hit},
        "head": {"source": head_source, "sha256": digest(head_archive), "files": len(head_paths), "cache_hit": head_hit},
    }
