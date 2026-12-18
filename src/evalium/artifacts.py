"""Serialize JSON artifacts through an atomic file replacement."""

import hashlib
import json


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
