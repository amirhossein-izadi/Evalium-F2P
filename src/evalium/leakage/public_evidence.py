"""Explain source-line matches backed by pre-PR tool evidence for the same case."""

import json
import re
import tarfile
from pathlib import PurePosixPath

from ..cache import digest
from ..artifacts import sha

_PAGE_HEADER = re.compile(r"^base ([^\r\n]+)\n")
_SOURCE_LINE = re.compile(r"^(\d+): (.*)$", re.M)


def _displayed_source(document, read_action=None):
    if document.get("kind") != "ObservationEvent" or document.get("tool_name") not in {
        "read_source", "find_base_examples",
    }:
        return
    observation = document.get("observation", {})
    if not isinstance(observation, dict):
        return
    payload = observation.get("payload")
    if observation.get("is_error") or not isinstance(payload, str):
        return
    if header := _PAGE_HEADER.match(payload):
        yield header[1], [line for _, line in _SOURCE_LINE.findall(payload[header.end():])]
        return
    if not payload.startswith("{"):
        call_id = document.get("tool_call_id")
        if (document["tool_name"] == "read_source" and read_action is not None
                and isinstance(call_id, str) and call_id == read_action.get("tool_call_id")
                and _SOURCE_LINE.match(payload)):
            action = read_action.get("action", {})
            if not isinstance(action, dict) or action.get("kind") != "ReadSource":
                return
            path, start, count = action.get("path"), action.get("start"), action.get("lines")
            if isinstance(path, str) and type(start) is int and type(count) is int:
                yield path, [line for number, line in _SOURCE_LINE.findall(payload) if start <= int(number) < start + count]
        return
    try:
        parsed = json.loads(payload)
    except ValueError:
        return
    if not isinstance(parsed, dict) or parsed.get("revision") != "base":
        return
    matches = parsed.get("matches")
    if not isinstance(matches, list):
        return
    for match in matches:
        if not isinstance(match, dict):
            continue
        path = match.get("path")
        if not isinstance(path, str):
            continue
        excerpt = match.get("source", "")
        lines = match.get("lines", [])
        if isinstance(excerpt, str) and isinstance(lines, list):
            yield path, [*excerpt.splitlines(), *lines]


def _base_archive(cache, case):
    record = json.loads((case / "result.json").read_bytes())
    if record["instance"] != case.name:
        return None
    key = sha(f"{record['image_id']}/{record['base_commit']}/{record['provisioning']['source_tree']}".encode())
    archive = cache / "sources" / f"{key}.tar"
    receipt = archive.with_suffix(".tar.sha256").read_text().strip()
    return archive if digest(archive) == receipt else None


def corroborated_lines(case, cache, observations, *, by_path=False):
    """Require both a displayed complete line and an exact line in the pinned base file."""
    if not observations or cache is None:
        return {}
    try:
        archive = _base_archive(cache, case)
        if archive is None:
            return {}
        sources = {}
        with tarfile.open(archive) as snapshot:
            for path, displayed in observations.items():
                relative = PurePosixPath(path)
                if relative.is_absolute() or any(part in {"..", ".git"} for part in relative.parts):
                    continue
                try:
                    member = snapshot.getmember(relative.as_posix())
                except KeyError:
                    continue
                if not member.isfile() or member.size > 1024 * 1024:
                    continue
                with snapshot.extractfile(member) as stream:
                    for number, line in enumerate(stream.read().decode("utf-8", errors="replace").splitlines(), 1):
                        text = line.strip()
                        if text in displayed:
                            key = (path, text) if by_path else text
                            sources.setdefault(key, {"revision": "base", "path": path, "line": number})
        return sources
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError):
        return {}
