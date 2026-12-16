"""Export revision-compatible import artifacts inside a Verified testbed."""
# This file runs under the image's Python, including Python 3.6.
import hashlib
import importlib.machinery
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


def _blob_matches(data, expected):
    header = b"blob " + str(len(data)).encode() + b"\0"
    digest = hashlib.sha1 if len(expected) == 40 else hashlib.sha256
    return digest(header + data).hexdigest().encode() == expected


def matches_revision(root, revision, metadata=None):
    listing = subprocess.check_output(["git", "ls-tree", "-r", "-z", revision], cwd=str(root))
    tracked = set()
    for row in listing.split(b"\0"):
        if not row:
            continue
        info, _, name = row.partition(b"\t")
        mode, kind, expected = info.split()
        path = root / os.fsdecode(name)
        if kind != b"blob" or not path.exists() and not path.is_symlink():
            return None
        if path.is_symlink() and mode == b"120000":
            data = os.fsencode(os.readlink(str(path)))
        elif path.is_file() and not path.is_symlink() and mode != b"120000":
            data = path.read_bytes()
        else:
            return None
        if not _blob_matches(data, expected):
            # Some official builds pin the first build requirement in place.
            # Verify every byte against the Git blob after undoing only that pin.
            match = re.match(br'\A\[build-system\]\s+requires\s*=\s*\[\s*"setuptools(==[0-9]+(?:\.[0-9]+)*)"', data)
            if (metadata is None or name != b"pyproject.toml" or mode != b"100644" or not match
                    or not _blob_matches(data[:match.start(1)] + data[match.end(1):], expected)):
                return None
            metadata["evalium.build_pin"] = "setuptools" + match.group(1).decode()
        tracked.add(path.relative_to(root))
    return tracked


def prepare_dependencies(root, temp, inputs=Path("/build-inputs"), testbed=Path("/testbed")):
    """Seed a private build directory. Nothing here is installed into the test interpreter."""
    env = dict(os.environ, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    metadata = {}
    if (inputs / "cache").is_dir():
        cache = Path(temp) / "cache"
        shutil.copytree(str(inputs / "cache"), str(cache))
        env["XDG_CACHE_HOME"] = str(cache)
        metadata["evalium.cache_inputs"] = ",".join(sorted(p.name for p in cache.glob("*/*")))
    wheels = sorted((inputs / "wheels").glob("*.whl"))
    if wheels:
        target = str(Path(temp) / "dependencies")
        subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--no-index",
                        "--no-deps", "--no-compile", "--target", target] + [str(w) for w in wheels],
                       cwd=temp, stdout=sys.stderr, check=True, env=env)
        env["PYTHONPATH"] = target
        metadata["evalium.wheels"] = ",".join(w.name for w in wheels)
    # Older setuptools builds keep resolved setup_requires here, outside Git.
    # Do not merge into (or follow a symlink from) a checkout-supplied directory.
    eggs = testbed / ".eggs"
    dest = root / ".eggs"
    if not os.path.lexists(str(dest)) and eggs.is_dir() and eggs.resolve() == eggs:
        copied = []
        for egg in sorted(eggs.glob("*.egg")):
            if egg.is_symlink() or not egg.is_dir() or any(p.is_symlink() for p in egg.rglob("*")):
                continue
            shutil.copytree(str(egg), str(dest / egg.name))
            copied.append(egg.name)
        if copied:
            metadata["evalium.eggs"] = ",".join(copied)
    return env, metadata


def export(root, package, tracked, metadata=None):
    package_dir = root / package
    if package_dir.resolve() != package_dir or not package_dir.is_dir():
        return
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    generated_version = Path(package) / "_version.py"
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT, pax_headers=metadata) as archive:
        for path in sorted(package_dir.rglob("*")):
            relative = path.relative_to(root)
            name = path.name.partition(".")[0]
            is_extension = any(path.name == name + suffix for suffix in suffixes)
            if relative in tracked or not (is_extension or relative == generated_version):
                continue
            if path.is_file() and path.resolve() == path:
                archive.add(str(path), arcname=str(relative), recursive=False)


def main():
    package, revision = sys.argv[1:]
    if revision:
        root = Path("/testbed")
        metadata = {}
        tracked = matches_revision(root, revision, metadata)
        if tracked is None:
            # Signal that the image's files cannot be attributed to this revision.
            sys.exit(3)
        export(root, package, tracked, metadata)
    else:
        with tempfile.TemporaryDirectory(prefix="evalium-build-") as temp:
            root = Path(temp) / "source"
            shutil.copytree("/build-source", str(root), symlinks=True)
            env, metadata = prepare_dependencies(root, temp)
            subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                           cwd=str(root), stdout=sys.stderr, check=True, env=env)
            export(root, package, set(), metadata)


if __name__ == "__main__":
    main()
