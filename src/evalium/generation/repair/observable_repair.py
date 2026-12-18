"""Identify the failed check in the writer's own file, without copying its values."""
import ast
from unittest import TestCase

from ...artifacts import sha


def _checks(method, line):
    pending = list(method.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        pending.extend(ast.iter_child_nodes(node))
        if getattr(node, "lineno", line + 1) > line or node.end_lineno < line:
            continue
        if isinstance(node, ast.Assert):
            yield "assert", [node.test]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
              and node.func.attr.startswith("assert") and callable(getattr(TestCase, node.func.attr, None))):
            name = node.func.attr
            unary = name in {"assertFalse", "assertTrue", "assertIsNone", "assertIsNotNone"}
            yield name, node.args[:1 if unary else 2]


def _sources(method, operands, line):
    """Include only unambiguous, straight-line assignments feeding this check."""
    refs = {n.id for expr in operands for n in ast.walk(expr) if isinstance(n, ast.Name)}
    stores = [n.id for n in ast.walk(method) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    for stmt in method.body:
        if stmt.lineno >= line:
            break
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in refs
                and stores.count(stmt.targets[0].id) == 1):
            yield stmt


def _focus(name, operands):
    nodes = [node for operand in operands for node in ast.walk(operand)]
    if name.startswith(("assertRaises", "assertWarns")):
        return "exception"
    if any(isinstance(n, ast.Attribute) and n.attr.startswith("_") or
           isinstance(n, ast.Name) and n.id in {"repr", "vars", "dir", "str"} for n in nodes):
        return "representation"
    if (name.startswith(("assertNot", "assertFalse", "assertIsNone", "assertIsNot")) or
            any(isinstance(n, (ast.NotIn, ast.NotEq, ast.IsNot, ast.Not)) for n in nodes)):
        return "absence"
    if name in {"assertTrue", "assertIsNotNone"} or any(
            isinstance(n, ast.Name) and n.id in {"len", "bool"} for n in nodes):
        return "predicate"
    if name in {"assertEqual", "assertListEqual", "assertTupleEqual"} and any(
            isinstance(n, (ast.Tuple, ast.List, ast.Dict)) for n in nodes):
        return "collection"
    return "value"


def observable_hint(stage, row, evidence):
    """Require repeatable head attribution and one unambiguous assertion site."""
    if evidence["kind"] not in {"assertion", "assertion_types"} or evidence.get("revision") != "head":
        return None
    line = evidence.get("test_line")
    heads = [obs for obs in row["observations"] if obs["revision"] == "head"]
    if (type(line) is not int or len(heads) != 2 or any(
            obs.get("test_line") != line or obs["status"] != "assertion_failure"
            or not obs.get("in_test_body") for obs in heads)):
        return None
    data = (stage / row["artifact"]).read_bytes()
    if sha(data) != row["sha256"]:
        raise ValueError("observable repair source digest mismatch")
    try:
        tree = ast.parse(data.decode())
    except (SyntaxError, ValueError, RecursionError):
        return None
    checks = [(method, check) for cls in tree.body if isinstance(cls, ast.ClassDef)
              for method in cls.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
              and method.name.startswith("test") and method.lineno <= line <= method.end_lineno
              for check in _checks(method, line)]
    if len(checks) != 1:
        return None
    method, (name, operands) = checks[0]
    producers = list(_sources(method, operands, line))
    focus = "types" if evidence["kind"] == "assertion_types" else _focus(
        name, operands + [stmt.value for stmt in producers]
    )
    hint = {"line": line, "check": name, "focus": focus}
    if len(producers) == 1:
        hint["producer_line"] = producers[0].lineno
    return hint
