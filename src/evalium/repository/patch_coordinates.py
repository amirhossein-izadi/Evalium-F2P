"""Use the positions where Git actually applied each hunk, retaining the raw patch."""

import os
from pathlib import Path
import re
import subprocess

_HEADER = re.compile(r"^@@ -(\d+)(,\d+)? \+(\d+)(,\d+)? @@")
_OFFSET = re.compile(r"Hunk #(\d+) succeeded at (\d+) \(offset ([+-]?\d+) lines?\)\.")


def _aligned(patch: str, diagnostics: str) -> str | None:
    """Git reports offsets against the new file. Translate both sides equally."""
    shifts = {}
    file = -1
    for message in diagnostics.splitlines():
        if message.startswith("Checking patch "):
            file += 1
        elif match := _OFFSET.fullmatch(message):
            number, start, offset = map(int, match.groups())
            shifts[file, number] = start, offset
    if not shifts:
        return None

    lines = patch.split("\n")
    file = -1
    hunk = 0
    for i, line in enumerate(lines):
        if line.startswith("diff --git ") or (
            line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")
            and (file == -1 or hunk)
        ):
            file += 1
            hunk = 0
        elif header := _HEADER.match(line):
            hunk += 1
            if shift := shifts.pop((file, hunk), None):
                start, offset = shift
                old, old_count, new, new_count = header.groups()
                if int(new) + offset != start or int(old) + offset < 0:
                    raise ValueError("Git offset disagrees with public patch")
                lines[i] = (f"@@ -{int(old) + offset}{old_count or ''} +{start}{new_count or ''} @@"
                            + line[header.end():])
    if shifts:
        raise ValueError("Unable to locate shifted Git hunk")
    return "\n".join(lines)


def apply_patch(head: Path, patch: str) -> str | None:
    result = subprocess.run(
        ["git", "apply", "--verbose", "-"], cwd=head, input=patch.encode(),
        env={**os.environ, "LC_ALL": "C"}, stderr=subprocess.PIPE, check=True,
    )
    return _aligned(patch, result.stderr.decode(errors="replace"))


def source_patch(case) -> str:
    return getattr(case, "aligned_patch", None) or case.patch
