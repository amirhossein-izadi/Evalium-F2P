"""Bounded static access hints from changed code in the exported base tree."""

import ast
import tokenize
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Strict

from ..tools.base_examples import corpus_for

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
MAX_FILES = 16
MAX_FILE_BYTES = 192 * 1024
MAX_ENTRIES = 6
SIGNATURE_CHARS = 1200
GROUNDED_WRITER_MODES = {"grounded", "grounded_v3"}
ROUTE_MODES = {"routes", "dynamic"} | GROUNDED_WRITER_MODES
DraftAccess = Annotated[bool, Strict()] | Literal["routes", "observables", "dynamic", "grounded", "grounded_v3"]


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
    value = prefix + name + "(" + ast.unparse(node.args) + ")"
    result = {"symbol": name, "line": node.lineno, "signature": value}
    if len(value) > SIGNATURE_CHARS:
        partial = _parameter_prefix(node.args, budget=SIGNATURE_CHARS - len(prefix + name + "(…)"))
        abbreviated = prefix + name + "(" + ", ".join([*partial, "…"]) + ")"
        result.update(signature=abbreviated if len(abbreviated) <= SIGNATURE_CHARS else None,
                      signature_truncated=True, signature_total_chars=len(value))
    return result


def _parameters(args):
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    for index, (arg, default) in enumerate(zip(positional, defaults), start=1):
        yield ast.unparse(arg) if default is None else f"{ast.unparse(arg)}={ast.unparse(default)}"
        if index == len(args.posonlyargs):
            yield "/"
    if args.vararg:
        yield "*" + ast.unparse(args.vararg)
    elif args.kwonlyargs:
        yield "*"
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        yield ast.unparse(arg) if default is None else f"{ast.unparse(arg)}={ast.unparse(default)}"
    if args.kwarg:
        yield "**" + ast.unparse(args.kwarg)


def _parameter_prefix(args, budget):
    parts = []
    for parameter in _parameters(args):
        budget -= len(parameter) + len(", ")
        if budget < 0:
            break
        parts.append(parameter)
    return parts


def read_module(base, relative):
    return read_module_result(base, relative)[0]


def read_module_result(base, relative):
    """Return the parsed module and the size of a file skipped by the AST limit."""
    path = base / relative
    try:
        if not path.is_relative_to(base) or path.resolve(strict=True) != path:
            return None, None
        if not path.is_file():
            return None, None
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            return None, size
        with tokenize.open(path) as stream:
            return ast.parse(stream.read()), None
    except (OSError, RuntimeError, SyntaxError, UnicodeError, ValueError):
        return None, None


def large_source_reference(path, revision, size):
    return {"path": path.as_posix(), "revision": revision,
            "size_bytes": size, "index_limit_bytes": MAX_FILE_BYTES}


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
    entries, unindexed = [], []
    for path in paths[:MAX_FILES]:
        before, base_size = read_module_result(base, path)
        after, head_size = read_module_result(head, path)
        for revision, size in (("base", base_size), ("head", head_size)):
            if size is not None:
                unindexed.append(large_source_reference(path, revision, size))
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
    if unindexed:
        evidence["unindexed_sources"] = unindexed
        evidence["read_source_hint"] = "Read unindexed files by path and revision with read_source."
    if mode in ROUTE_MODES:
        from .access_routes import add_routes

        evidence["route_search"] = add_routes(base, entries)
    if isinstance(mode, str):
        evidence["mode"] = mode
    return evidence


def executed_access(sandbox, access, *, panel=None):
    """Match code-object starts to base declarations, including decorators."""
    base = Path(sandbox.case.base).resolve()
    head = Path(sandbox.case.head).resolve()

    def descriptor(path, owner, node):
        first = min((part.lineno for part in node.decorator_list), default=node.lineno)
        return {"path": path, "first_line": first, "symbol": f"{owner}.{node.name}" if owner else node.name}

    focus = []
    scope = "changed_base_definition"
    for entry in access["entries"]:
        path = entry["path"]
        module = read_module(base, Path(path))
        if module is None:
            continue
        for owner, node in definitions(module.body):
            if node.lineno == entry["focal"]["line"]:
                focus.append(descriptor(path, owner, node))
                break
    if not focus:
        scope = "enclosing_base_class"
        for name, changed in sorted(sandbox.changed.items())[:MAX_FILES]:
            path = Path(name)
            if path.suffix != ".py" or path.is_absolute() or ".." in path.parts or corpus_for(path) is not None:
                continue
            after = read_module(head, path)
            before = read_module(base, path)
            if after is None or before is None:
                continue
            owners = {node.name for node in after.body if isinstance(node, ast.ClassDef)
                      and any(node.lineno <= point <= node.end_lineno for point in changed)}
            focus.extend(descriptor(name, owner, node) for owner, node in definitions(before.body)
                         if owner in owners)
            if len(focus) >= 24:
                break
    if not focus:
        return {"status": "no_base_definition", "routes": []}
    result = sandbox.trace_access(focus[:24], panel=panel) if panel else sandbox.trace_access(focus[:24])
    return {"status": result["status"], "routes": result.get("routes", []), "focus_scope": scope,
            "panel_target": (panel or sandbox.native_panel or {}).get("target")}
