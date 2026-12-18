"""Materialize only build outputs belonging to the evaluated revision."""
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

from ..cache import digest, materialize
from ..artifacts import sha
from .build_inputs import build_inputs, build_lock
from .project_config import discovered_sibling, native_package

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
        if (path.is_absolute() or ".." in path.parts or path.suffix != ".py"
                or path.name in BUILD_MODULES or path in extensions or "_build_utils" in path.parts):
            return False
        before, after = base / path, head / path
        if any(p.resolve() != root.resolve() / path or not p.is_file()
               for root, p in ((base, before), (head, after))):
            return False
        if not path.is_relative_to(package):
            if not discovered_sibling(base, package, path):
                return False
            # Sibling native artifacts aren't included in the main package export.
            sibling = base.joinpath(*path.parts[:2])
            if any(p.suffix in {".pyx", ".pxd", ".pxi", ".so", ".c", ".cpp", ".h", ".rs"}
                   or p.name in {"setup.py", "meson.build", "CMakeLists.txt"} or p.is_symlink()
                   for p in sibling.rglob("*")):
                return False
        if any(b"cython" in p.read_bytes().lower() for p in (before, after)):
            return False
    return bool(changes)


def provision_artifacts(cache, image_run, image, python, repo, revision, base, head, patch):
    package = PACKAGES.get(repo) or native_package(base)
    if package is None:
        return None
    worker = WORKER.read_text()
    locked = build_lock().get(repo, {})

    def archive(snapshot, source_revision, source_digest):
        key = sha(json.dumps([image, package, source_revision, source_digest, sha(worker.encode()),
                              locked if not source_revision else {}], sort_keys=True).encode())

        def export(stream):
            cmd = (image, python, "-c", worker, package, source_revision)
            if source_revision:
                image_run(*cmd, mounts=(), timeout=120, stdout=stream, stderr=subprocess.PIPE)
                return
            with build_inputs(cache, image_run, image, python, package, base, locked) as inputs:
                image_run(*cmd, mounts=((snapshot, "/build-source"), *inputs), timeout=900,
                          stdout=stream, stderr=subprocess.PIPE)

        return materialize(cache / "build-artifacts" / (key + ".tar"), export)

    def build(snapshot, source_digest):
        try:
            return archive(snapshot, "", source_digest)
        except subprocess.CalledProcessError as exc:
            lines = (exc.stderr or b"").decode(errors="replace").strip().splitlines()
            cause = next((s for s in reversed(lines) if "error:" in s.lower()
                          and "CalledProcessError" not in s), lines[-1] if lines else "unknown build error")
            raise ValueError(f"Offline build failed for {repo}: {cause[:500]}. "
                             "Check pinned dependencies in EVALIUM_BUILD_DEPS_FILE.") from exc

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

    def receipt(source, file, paths, hit):
        result = {"source": source, "sha256": digest(file), "files": len(paths), "cache_hit": hit}
        if source == "revision_build":
            with tarfile.open(file) as bundle:
                result["build_inputs"] = {k: v for k, v in bundle.pax_headers.items()
                                          if k in {"evalium.cache_inputs", "evalium.eggs", "evalium.wheels"}}
            result["pinned_inputs"] = {name: spec["sha256"] for name, spec in locked.items()}
        return result

    return {"base": receipt(base_source, base_archive, base_paths, base_hit),
            "head": receipt(head_source, head_archive, head_paths, head_hit),
            "reused_base_on_head": base_archive == head_archive}
