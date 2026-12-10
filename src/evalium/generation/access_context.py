"""Bounded static access hints from changed code in the exported base tree."""

import ast
import tokenize
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Strict

from .tools.base_examples import corpus_for

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
MAX_FILES = 16
MAX_FILE_BYTES = 192 * 1024
MAX_ENTRIES = 6
DraftAccess = Annotated[bool, Strict()] | Literal["routes", "observables"]


def definitions(body, owner=None):
    """Read module functions and direct methods, preserving their scopes."""
    for node in body:
        if isinstance(node, FUNCTION):
            yield owner, node
        elif isinstance(node, ast.ClassDef) and owner is None:
            yield from definitions(node.body, node.name)


def body_nodes(function):
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (*FUNCTION, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def calls_in(function):
    return (node for node in body_nodes(function) if isinstance(node, ast.Call))


def local_target(owner, call):
    if isinstance(call.func, ast.Name):
        return None, call.func.id
    if (owner and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "self"):
        return owner, call.func.attr
    return None


def signature(owner, node):
    name = f"{owner}.{node.name}" if owner else node.name
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return {"symbol": name, "line": node.lineno,
            "signature": (prefix + name + "(" + ast.unparse(node.args) + ")")[:360]}


def read_module(base, relative):
    path = base / relative
    try:
        if not path.is_relative_to(base) or path.resolve(strict=True) != path:
            return None
        if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            return None
        with tokenize.open(path) as stream:
            return ast.parse(stream.read())
    except (OSError, RuntimeError, SyntaxError, UnicodeError, ValueError):
        return None


def changed_observables(function, points):
    """Suggest what to check without reading any expected value from head."""
    kinds = set()
    for node in body_nodes(function):
        if not isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom, ast.Raise, ast.Attribute)):
            continue
        if not any(node.lineno <= point <= node.end_lineno for point in points):
            continue
        if isinstance(node, ast.Return):
            kinds.add("return_value")
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            kinds.add("iteration_result")
        elif isinstance(node, ast.Raise):
            kinds.add("exception_behavior")
        elif (isinstance(node.ctx, (ast.Store, ast.Del)) and isinstance(node.value, ast.Name)
              and node.value.id == "self"):
            kinds.add("state_observable_via_public_api")
    return sorted(kinds)


def access_hints(base, head, changed_paths, *, mode=True):
    """Cite likely call sites, without imports, runtime tracing or observed outputs."""
    base = Path(base).resolve(strict=True)
    head = Path(head).resolve(strict=True)
    paths = sorted(Path(name) for name in changed_paths)
    paths = [p for p in paths if p.suffix == ".py" and not p.is_absolute()
             and ".." not in p.parts and not any(part.startswith(".") for part in p.parts)
             and corpus_for(p) is None]
    entries = []
    for path in paths[:MAX_FILES]:
        before = read_module(base, path)
        after = read_module(head, path)
        if before is None or after is None:
            continue
        functions = list(definitions(before.body))
        changed = changed_paths[path.as_posix()]
        # Locate changes in head, then look up only the old definitions by scope.
        changed_symbols = {(owner, node.name): node for owner, node in definitions(after.body)
                           if any(node.lineno <= point <= node.end_lineno for point in changed)}
        focal = {(owner, node.name): node for owner, node in functions
                 if (owner, node.name) in changed_symbols}
        callers = {key: [] for key in focal}
        for owner, node in functions:
            if node.name.startswith("_") and node.name != "__init__":
                continue
            for call in calls_in(node):
                target = local_target(owner, call)
                if target in callers and target != (owner, node.name) and len(callers[target]) < 2:
                    if any(caller["line"] == node.lineno for caller in callers[target]):
                        continue
                    callers[target].append({**signature(owner, node), "call_line": call.lineno})
        for (owner, name), node in focal.items():
            entry = {"path": path.as_posix(), "focal": signature(owner, node),
                     "possible_callers": callers[(owner, name)]}
            if mode == "observables":
                entry["observable_kinds"] = changed_observables(changed_symbols[(owner, name)], changed)
            entries.append(entry)
    entries.sort(key=lambda entry: not entry["possible_callers"])
    entries = entries[:MAX_ENTRIES]
    evidence = {"kind": "static_base_access", "status": "found" if entries else "no_base_definition",
                "entries": entries}
    if mode == "routes":
        from .access_routes import add_routes

        evidence["route_search"] = add_routes(base, entries)
    if isinstance(mode, str):
        evidence["mode"] = mode
    return evidence
