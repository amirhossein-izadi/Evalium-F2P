"""Read a configured registry mirror and its trusted official manifest digests."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

_REGISTRY = r"(?:localhost|[a-z0-9-]+(?:\.[a-z0-9-]+)+|[a-z0-9-]+(?=:\d))"
_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_PREFIX = re.compile(rf"{_REGISTRY}(?::[0-9]+)?(?:/{_COMPONENT})*")
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")


def is_sha256(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def official_repositories(reference):
    repository = reference.rsplit(":", 1)[0]
    return {repository, f"docker.io/{repository}", f"index.docker.io/{repository}"}


@dataclass(frozen=True)
class MirrorImage:
    reference: str
    digest: str

    def expected_cached_digests(self, upstream):
        return {self.reference, *(f"{name}@{self.digest}" for name in official_repositories(upstream))}


def mirror_image(reference, *, recorded_digest=None):
    prefix = os.environ.get("EVALIUM_IMAGE_MIRROR")
    if not prefix:
        return None
    prefix = prefix.rstrip("/")
    if not _PREFIX.fullmatch(prefix):
        raise ValueError("EVALIUM_IMAGE_MIRROR must be a registry host with an optional port and repository prefix")
    repository = reference.rsplit(":", 1)[0]
    if recorded_digest is not None:
        if not is_sha256(recorded_digest):
            raise ValueError("Recorded registry manifest digest is not a sha256 digest")
        return MirrorImage(f"{prefix}/{repository}@{recorded_digest}", recorded_digest)
    lock = os.environ.get("EVALIUM_IMAGE_DIGESTS_FILE")
    if not lock:
        raise ValueError("EVALIUM_IMAGE_MIRROR requires EVALIUM_IMAGE_DIGESTS_FILE with trusted official manifest digests")
    try:
        pins = json.loads(Path(lock).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read EVALIUM_IMAGE_DIGESTS_FILE: {type(exc).__name__}") from exc
    digest = pins.get(reference) if isinstance(pins, dict) else None
    if not is_sha256(digest):
        raise ValueError(f"EVALIUM_IMAGE_DIGESTS_FILE needs a trusted sha256 manifest digest for {reference}")
    return MirrorImage(f"{prefix}/{repository}@{digest}", digest)
