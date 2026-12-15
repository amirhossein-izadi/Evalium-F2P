"""Route structured drafts using only public, changed Python expressions."""

import ast
from hashlib import sha256


def _signals(line):
    # A fragment that cannot be parsed independently contributes no evidence.
    if line.startswith(("if ", "elif ")) and line.endswith(":"):
        line = line.split(maxsplit=1)[1][:-1]
    try:
        tree = ast.parse(line)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
                yield "boundary"
            if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                yield "membership"
            if any(isinstance(x, ast.Constant) and x.value is None
                   for x in (node.left, *node.comparators)):
                yield "missing_value"
        elif isinstance(node, ast.IfExp):
            yield "conditional_result"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"isinstance", "issubclass", "hasattr"}:
                yield "type_or_capability"
            elif node.func.id == "getattr" and len(node.args) == 3:
                yield "attribute_default"


def route(patch: str) -> dict:
    """An opportunity to test two outcomes, never a source of expected values."""
    evidence = {}
    python = hunk = False
    for index, raw in enumerate(patch.splitlines(), 1):
        if raw.startswith("diff --git "):
            python = hunk = False
        elif not hunk and raw.startswith("+++ "):
            python = raw.split("\t", 1)[0].endswith(".py")
        elif raw.startswith("@@ "):
            hunk = True
        elif python and hunk and raw.startswith("+"):
            for reason in _signals(raw[1:].strip()):
                evidence.setdefault(reason, index)
    return {"enabled": bool(evidence), "signals": evidence, "patch_chars": len(patch),
            "patch_sha256": sha256(patch.encode()).hexdigest()}
