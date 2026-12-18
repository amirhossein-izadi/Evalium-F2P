"""Bind replay to the actual preflight panel and native outputs, not cache hits."""

import json

from ..artifacts import sha


def environment_digest(sandbox, panel):
    build = sandbox.provisioning.get("build_artifacts")
    artifacts = {side: build[side]["sha256"] for side in ("base", "head")} if build else {}
    return sha(json.dumps({"panel": panel, "artifacts": artifacts}, sort_keys=True).encode())


def replay_options(sandbox, options, records):
    """Only execute regenerated trusted recipes, never a command from a report."""
    pins = {r.get("preflight_sha256") for r in records}
    if not pins or pins == {None}:
        return options  # Legacy records lack a preflight pin.
    if len(pins) != 1:
        raise ValueError("Conflicting preflight panels or build artifacts across candidates")
    matches = [p for p in options if environment_digest(sandbox, p) in pins]
    if len(matches) != 1:
        raise ValueError("Cannot reproduce the pinned preflight panel and build artifacts")
    return matches
