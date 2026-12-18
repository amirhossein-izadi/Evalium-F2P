"""Check candidate setup in both snapshots before spending a repair dispatch."""

import ast
import re
from collections import Counter

from ...artifacts import sha


def _bootstrap(node):
    """Only omit guarded initialization calls from a disposable diagnostic copy."""
    if not isinstance(node, ast.If) or node.orelse or not isinstance(node.test, ast.UnaryOp):
        return False
    if not isinstance(node.test.op, ast.Not) or not isinstance(node.test.operand, ast.Attribute):
        return False
    return all(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
               and isinstance(stmt.value.func, ast.Attribute)
               and stmt.value.func.attr in {"configure", "setup", "initialize"}
               for stmt in node.body)


def _scope(evidence):
    """Probe a repeatable blocker on the fixed revision, never a base-only failure."""
    kind, status = evidence["kind"], evidence.get("status")
    if evidence.get("revision") == "base" or kind == "syntax":
        return None
    if kind in {"import", "relative_import"}:
        return "body_import" if evidence.get("test_line") else "import"
    if status == "load_error":
        return "load"
    if status == "nonstandard_outcome" or (
        status in {"error", "assertion_failure"} and not evidence.get("test_line")
    ):
        return "fixture"
    return None


def _registration(tree, observations):
    """Accept a narrow, repeated library opt-in hint. Never execute exception text."""
    if Counter(o.get("revision") for o in observations) != {"base": 2, "head": 2}:
        return None
    if any(o.get("exception") != "ImportError" for o in observations):
        return None
    locations = set()
    for row in observations:
        line = row.get("test_line")
        if not line:
            frames = re.findall(r'File "/candidate.py", line ([0-9]{1,6}),', row.get("detail") or "")
            if not frames:
                return None
            line = int(frames[-1])
        locations.add(line)
    if len(locations) != 1:
        return None
    line = locations.pop()
    tails = {(o.get("detail") or "").rstrip().rpartition("\n")[2] for o in observations}
    if len(tails) != 1:
        return None
    hint = tails.pop()
    if len(hint) > 180:
        return None
    match = re.fullmatch(r"from ([A-Za-z]\w*(?:\.[A-Za-z]\w*)*) import (enable_[A-Za-z]\w*)", hint, re.ASCII)
    if not match:
        return None
    module, symbol = match.groups()
    target = symbol.removeprefix("enable_").replace("_", "").lower()
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom) and node.lineno <= line <= node.end_lineno
                and not node.level and node.module
                and module.split(".")[0] == node.module.split(".")[0]
                and any(alias.name.replace("_", "").lower() == target for alias in node.names)):
            return {"module": module, "name": symbol}
    return None


def plan(source, evidence, observations=()):
    scope = _scope(evidence)
    if not scope:
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    lines = source.splitlines(keepends=True)
    omit = []
    if evidence.get("status") == "load_error" and evidence["kind"] not in {"import", "relative_import"}:
        for node in tree.body:
            if _bootstrap(node):
                omit.append([node.lineno, node.end_lineno])
                for i in range(node.lineno - 1, node.end_lineno):
                    lines[i] = "\n"
    tested = "".join(lines).encode()
    record = {"scope": scope, "input": sha(source.encode()), "omitted_guards": omit}
    if scope in {"import", "body_import"}:
        registration = _registration(tree, observations)
        if registration:
            record["registration_hint"] = registration
    if scope == "body_import":
        # A placeholder never executes this line. Reuse the actual repeated screen.
        return None, record
    record["probe"] = sha(tested)
    return tested, record


def project(row, size):
    """No traceback, exception values, paths or model-controlled strings in feedback."""
    status = row.get("status")
    if status not in ("setup_ready", "load_failed", "fixture_failed"):
        return {"status": "unverified"}
    line = row.get("line")
    if status != "setup_ready" and type(line) is int and 1 <= line <= size:
        return {"status": status, "line": line}
    return {"status": status}


def inspect_setup(sandbox, source, evidence, observations=()):
    probe = plan(source, evidence, observations)
    if not probe:
        return None
    candidate, record = probe
    if candidate is None:
        return record
    record["observed"] = {
        side: project(sandbox.observe(side, candidate, "setup_probe"), len(source.splitlines()))
        for side in ("base", "head")
    }
    return record


def verify_setup(record, source, evidence, observations=()):
    probe = plan(source, evidence, observations)
    if probe is None:
        if record is not None:
            raise ValueError("unexpected setup probe")
        return
    candidate, expected = probe
    if candidate is None:
        if record != expected:
            raise ValueError("invalid body import evidence")
        return
    if not isinstance(record, dict) or not isinstance(record.get("observed"), dict):
        raise ValueError("missing setup probe")
    observed = record["observed"]
    if (record != dict(expected, observed=observed) or set(observed) != {"base", "head"}
            or any(not isinstance(r, dict) or project(r, len(source.splitlines())) != r for r in observed.values())):
        raise ValueError("invalid setup probe")
