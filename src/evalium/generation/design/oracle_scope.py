"""Locate possible loss of distinctions in a passing writer draft. Never grade it."""
import ast
import re

from ...artifacts import sha


def _continuation(node):
    # Consider only literal fragments, never evaluate writer code.
    fragments = []
    pending = [node]
    while pending:
        part = pending.pop()
        if isinstance(part, ast.BinOp) and isinstance(part.op, ast.Add):
            pending.extend((part.right, part.left))
        elif isinstance(part, ast.Constant) and isinstance(part.value, str):
            fragments.append(part.value)
        elif (isinstance(part, ast.Call) and isinstance(part.func, ast.Name)
              and part.func.id == "chr" and not part.keywords and len(part.args) == 1
              and isinstance(part.args[0], ast.Constant) and part.args[0].value == 92):
            fragments.append("\\")
        else:
            return False
    return bool(re.search(r"(?<!\\)(?:\\\\)*\\\r?\n", "".join(fragments)))


def _joined(expr):
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "join" and isinstance(expr.func.value, ast.Constant)
            and isinstance(expr.func.value.value, str))


def scope_sites(stage, row):
    """Expose only a line per concern in the candidate, never operands or observed output."""
    data = (stage / row["artifact"]).read_bytes()
    if sha(data) != row["sha256"]:
        raise ValueError("oracle scope source digest mismatch")
    try:
        tree = ast.parse(data.decode())
    except (SyntaxError, UnicodeError, RecursionError, ValueError):
        return {}
    sites = {}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for method in cls.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name.startswith("test"):
                _inspect(method, sites)
    return sites


def _inspect(method, sites):
    bindings = {}
    for node in sorted(ast.walk(method), key=lambda n: getattr(n, "lineno", 0)):
        if isinstance(node, ast.Assign):
            if _continuation(node.value):
                sites.setdefault("boundary", node.lineno)
            for name in node.targets:
                if isinstance(name, ast.Name):
                    bindings[name.id] = node.value
        elif isinstance(node, ast.Assert):
            _predicate(node.test, node.lineno, bindings, sites)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"):
            if node.func.attr == "assertIn" and len(node.args) >= 2:
                if _joined(_resolve(node.args[1], bindings)):
                    sites.setdefault("join", node.lineno)
            elif node.func.attr == "assertTrue" and node.args:
                _predicate(node.args[0], node.lineno, bindings, sites)


def _resolve(expr, bindings):
    return bindings.get(expr.id, expr) if isinstance(expr, ast.Name) else expr


def _predicate(expr, line, bindings, sites):
    expr = _resolve(expr, bindings)
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
        sites.setdefault("alternative", line)
    if (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.In)
            and _joined(_resolve(expr.comparators[0], bindings))):
        sites.setdefault("join", line)
