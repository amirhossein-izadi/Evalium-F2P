"""Export revision-compatible import artifacts inside a Verified testbed."""
# This file runs under the image's Python, including Python 3.6.
import hashlib
import importlib.machinery
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


def matches_revision(root, revision):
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
        header = b"blob " + str(len(data)).encode() + b"\0"
        digest = hashlib.sha1 if len(expected) == 40 else hashlib.sha256
        if digest(header + data).hexdigest().encode() != expected:
            return None
        tracked.add(path.relative_to(root))
    return tracked


def export(root, package, tracked):
    package_dir = root / package
    if package_dir.resolve() != package_dir or not package_dir.is_dir():
        return
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    generated_version = Path("lib/matplotlib/_version.py")
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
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
        tracked = matches_revision(root, revision)
        if tracked is None:
            # Signal that the image's files cannot be attributed to this revision.
            sys.exit(3)
        export(root, package, tracked)
    else:
        with tempfile.TemporaryDirectory(prefix="evalium-build-") as temp:
            root = Path(temp) / "source"
            shutil.copytree("/build-source", str(root), symlinks=True)
            subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                           cwd=str(root), stdout=sys.stderr, check=True)
            export(root, package, set())


if __name__ == "__main__":
    main()
