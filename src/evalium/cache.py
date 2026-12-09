"""Integrity-checked files shared by workers on one POSIX filesystem."""
from contextlib import contextmanager
import fcntl
import hashlib
from pathlib import Path
import tempfile


@contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def materialize(target, produce, *, expected=None):
    """Populate by atomic rename. Locally produced files also get a checksum."""
    receipt = target.with_name(target.name + ".sha256")
    with file_lock(target.with_name(target.name + ".lock")):
        required = expected
        if required is None and receipt.exists():
            required = receipt.read_text().strip()
        if target.is_file() and required is not None and digest(target) == required:
            return target, True
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            with staging.open("wb") as stream:
                produce(stream)
            actual = digest(staging)
            if expected is not None and actual != expected:
                raise ValueError(f"Checksum mismatch: {target.name}")
            staging.replace(target)
            if expected is None:
                # The per-key lock protects readers. An interrupted receipt
                # write makes the next worker regenerate the archive.
                receipt.write_text(actual + "\n")
        finally:
            staging.unlink(missing_ok=True)
        return target, False
