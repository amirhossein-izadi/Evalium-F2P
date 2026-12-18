"""Restore a previously screened finally block after an unavailable method masks a test."""
import ast

from ...artifacts import sha
from .failure_repair import repair_evidence
from .repair_progress import blocked_access


def _shape(statements):
    return [ast.dump(stmt) for stmt in statements]


def _has_check(body):
    for stmt in body:
        if isinstance(stmt, ast.Assert):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            callee = stmt.value.func
            if (isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name)
                    and callee.value.id == "self" and callee.attr.startswith("assert")):
                return True
    return False


def restore_finally(previous, source, row):
    """Remove only an extra, standalone, missing no-argument call in finally.

    An identical nonempty remainder must have run in the previous test. Reparse
    and compare the whole AST to ensure no other statements, including the
    oracle, are changed. No inferred API substitution or exception suppression.
    """
    if (repair_evidence(row) or {}).get("kind") != "call_contract":
        return None
    blocked = blocked_access(row, source)
    if not blocked or not blocked["in_finally"]:
        return None
    line = blocked["line"]
    access = blocked["access"]
    receiver, method = access.split(".")
    if receiver in {"self", "cls"} or method.startswith(("assert", "fail", "skip", "_")):
        return None
    expression = access + "()"
    # Require the last traceback frame itself to point to the submitted call.
    for obs in row["observations"]:
        frames = obs["detail"].strip().splitlines()
        if (len(frames) < 3 or not frames[-3].strip().startswith(f'File "/candidate.py", line {line}, in test')
                or frames[-2].strip() != expression):
            return None
    lines = source.decode().splitlines(keepends=True)
    if lines[line - 1].strip() != expression:
        return None
    try:
        tree = ast.parse(source.decode())
        old = ast.parse(previous.decode())
        if any(isinstance(n, ast.Attribute) and n.attr == method for n in ast.walk(old)):
            return None
        blocks = [_shape(n.finalbody) for n in ast.walk(old)
                  if isinstance(n, ast.Try) and n.finalbody]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try) or len(node.finalbody) < 2 or not _has_check(node.body):
                continue
            for index, stmt in enumerate(node.finalbody):
                if (not isinstance(stmt, ast.Expr) or stmt.lineno != line or stmt.end_lineno != line
                        or not isinstance(stmt.value, ast.Call) or ast.unparse(stmt.value) != expression):
                    continue
                del node.finalbody[index]
                if _shape(node.finalbody) not in blocks:
                    return None
                del lines[line - 1]
                repaired = "".join(lines)
                if ast.dump(ast.parse(repaired)) == ast.dump(tree):
                    return repaired.encode()
                return None
    except (SyntaxError, RecursionError):
        return None
    return None


def proposal(stage, checkpoint, failed):
    if (repair_evidence(checkpoint) or {}).get("kind") != "passes_both":
        return None
    previous = (stage / checkpoint["artifact"]).read_bytes()
    if sha(previous) != checkpoint["sha256"]:
        raise ValueError("teardown checkpoint digest mismatch")
    fixed = restore_finally(previous, (stage / failed["artifact"]).read_bytes(), failed)
    if fixed is None:
        return None
    return fixed, {"checkpoint": checkpoint["sha256"], "input": failed["sha256"], "output": sha(fixed)}
