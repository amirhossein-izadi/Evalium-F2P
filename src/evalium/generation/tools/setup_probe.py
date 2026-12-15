"""Check candidate setup in both snapshots before spending a repair dispatch."""

import ast

from ...case import sha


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


def plan(source, evidence):
    if evidence.get("status") not in {"load_error", "nonstandard_outcome"} and evidence["kind"] not in {
        "import", "relative_import", "lifecycle", "missing_binding", "call_contract", "storage", "runtime",
    }:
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
    return tested, {"input": sha(source.encode()), "probe": sha(tested), "omitted_guards": omit}


def project(row, size):
    """No traceback, exception values, paths or model-controlled strings in feedback."""
    status = row.get("status")
    if status not in ("setup_ready", "load_failed", "fixture_failed"):
        return {"status": "unverified"}
    line = row.get("line")
    if status != "setup_ready" and type(line) is int and 1 <= line <= size:
        return {"status": status, "line": line}
    return {"status": status}


def inspect_setup(sandbox, source, evidence):
    probe = plan(source, evidence)
    if not probe:
        return None
    candidate, record = probe
    record["observed"] = {
        side: project(sandbox.observe(side, candidate, "setup_probe"), len(source.splitlines()))
        for side in ("base", "head")
    }
    return record


def verify_setup(record, source, evidence):
    probe = plan(source, evidence)
    if probe is None:
        if record is not None:
            raise ValueError("unexpected setup probe")
        return
    _, expected = probe
    if not isinstance(record, dict) or not isinstance(record.get("observed"), dict):
        raise ValueError("missing setup probe")
    observed = record["observed"]
    if (record != dict(expected, observed=observed) or set(observed) != {"base", "head"}
            or any(not isinstance(r, dict) or project(r, len(source.splitlines())) != r for r in observed.values())):
        raise ValueError("invalid setup probe")
