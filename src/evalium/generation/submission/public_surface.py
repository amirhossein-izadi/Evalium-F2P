"""Detect explicit dependencies on non-public Python names without running code."""
import ast

from ...artifacts import sha


def _private(name):
    return name.startswith("_") and name != "_" and not (name.startswith("__") and name.endswith("__"))


def _private_path(path):
    return any(_private(part) for part in path.split("."))


def _local_helpers(tree):
    return {node.name for cls in tree.body if isinstance(cls, ast.ClassDef)
            for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _findings(tree):
    helpers = _local_helpers(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module and _private_path(node.module):
                yield node.lineno, "module", node.module
            for alias in node.names:
                if _private_path(alias.name):
                    yield node.lineno, "import", alias.name
        elif isinstance(node, ast.Attribute) and _private(node.attr):
            if isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"} and node.attr in helpers:
                continue
            yield node.lineno, "attribute", node.attr
        elif isinstance(node, ast.Call) and len(node.args) >= 2:
            function = node.func
            if isinstance(function, ast.Name) and function.id in {"getattr", "hasattr", "setattr", "delattr"}:
                key = node.args[1]
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and _private(key.value):
                    yield node.lineno, "reflection", key.value


def public_surface(source):
    """Syntactic screening only. Syntax errors still go to the regular verifier."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return {"status": "unparsed"}
    hits = sorted(set(_findings(tree)))
    if not hits:
        return {"status": "no_explicit_private_access"}
    return {"status": "private_access", "sha256": sha(source.encode()), "count": len(hits),
            "examples": [{"line": line, "kind": kind, "name": name} for line, kind, name in hits[:4]]}
