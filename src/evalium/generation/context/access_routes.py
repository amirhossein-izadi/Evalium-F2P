"""Bounded reverse call paths from statically resolvable base-tree calls."""

import ast
from collections import defaultdict, deque
import os
from pathlib import Path

from .access_context import calls_in, definitions, local_target, read_module, signature
from ..tools.base_examples import corpus_for

MAX_ROUTE_MODULES = 64
MAX_DISCOVERED_PATHS = 768
MAX_DISCOVERED_DIRECTORIES = 256
MAX_DEPTH = 4
MAX_SEARCH_STATES = 128


def module_name(path):
    parts = path.with_suffix("").parts
    if parts and parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts[:-1] if parts[-1:] == ("__init__",) else parts)


def base_paths(base, focal_paths):
    """Prioritize the focal modules and siblings before scanning other packages."""
    paths = []
    preferred = {part for path in focal_paths for part in path.parts[:2]}
    for index, (folder, dirs, names) in enumerate(os.walk(base, followlinks=False)):
        if index == MAX_DISCOVERED_DIRECTORIES:
            break
        dirs[:] = sorted((d for d in dirs if not d.startswith((".", "__pycache__"))
                         and d.lower() not in {"test", "tests", "testing", "docs", "doc"}),
                         key=lambda d: (d not in preferred, d))
        for name in sorted(names):
            path = (Path(folder) / name).relative_to(base)
            if path.suffix == ".py" and not name.startswith(".") and corpus_for(path) is None:
                paths.append(path)
                if len(paths) == MAX_DISCOVERED_PATHS:
                    break
        if len(paths) == MAX_DISCOVERED_PATHS:
            break
    def distance(path, focal):
        shared = Path(os.path.commonpath((path, focal)))
        return len(path.parts) + len(focal.parts) - 2 * len(shared.parts)

    unique = set(paths) | focal_paths
    return sorted(unique, key=lambda path: (
        path not in focal_paths, min(distance(path, focal) for focal in focal_paths), path.as_posix(),
    ))[:MAX_ROUTE_MODULES]


def imports(tree, path):
    bindings = {}
    name = module_name(path)
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                first = alias.name.split(".")[0]
                bindings[alias.asname or first] = alias.name if alias.asname else first
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                if node.level > len(parts):
                    continue
                prefix = ".".join([*parts[:len(parts) - node.level + 1], *([prefix] if prefix else [])])
            for alias in node.names:
                if alias.name != "*":
                    bindings[alias.asname or alias.name] = ".".join(filter(None, (prefix, alias.name)))
    return bindings


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        if parent:
            return parent + "." + node.attr
    return None


def shadowed_names(function):
    args = function.args
    names = {node.arg for node in (*args.posonlyargs, *args.args, *args.kwonlyargs)
             + tuple(arg for arg in (args.vararg, args.kwarg) if arg)}
    for statement in function.body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names.add(node.id)
            elif isinstance(node, ast.alias):
                names.add(node.asname or node.name.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


def reverse_calls(base, paths):
    nodes, aliases, qualified = {}, {}, defaultdict(list)
    for path in paths:
        tree = read_module(base, path)
        if tree is None:
            continue
        aliases[path] = imports(tree, path)
        for owner, node in definitions(tree.body):
            key = (path, owner, node.name)
            nodes[key] = node
            qualified[".".join(filter(None, (module_name(path), owner, node.name)))].append(key)
    edges = defaultdict(dict)
    for caller, node in nodes.items():
        path, owner, _ = caller
        shadows = shadowed_names(node)
        for call in calls_in(node):
            name = dotted_name(call.func)
            if not name:
                continue
            root, _, suffix = name.partition(".")
            if root in shadows and root != "self":
                continue
            if root in aliases[path] and root not in shadows:
                target_name = ".".join(filter(None, (aliases[path][root], suffix)))
                targets = qualified[target_name]
                if len(targets) != 1:
                    continue
                target, = targets
            else:
                local = local_target(owner, call)
                if local is None:
                    continue
                target = (path, *local)
            if target in nodes and target != caller:
                edges[target].setdefault(caller, call.lineno)
    return nodes, edges, len(aliases)


def entry_routes(focal, edges):
    """Find bounded simple paths, preferring distinct public entry points."""
    queue = deque([((focal, None),)])
    states = 1
    routes = {}
    alternate = None
    while queue:
        chain = queue.popleft()
        target, _ = chain[0]
        _, owner, name = target
        if len(chain) > 1 and not name.startswith("_") and (not owner or not owner.startswith("_")):
            if target not in routes:
                routes[target] = chain[:-1]
                if len(routes) == 2:
                    break
            elif alternate is None:
                alternate = chain[:-1]
        if len(chain) > MAX_DEPTH or states == MAX_SEARCH_STATES:
            continue
        for caller, line in edges.get(target, {}).items():
            if any(caller == key for key, _ in chain):
                continue
            queue.append(((caller, line), *chain))
            states += 1
            if states == MAX_SEARCH_STATES:
                break
    if len(routes) == 1 and alternate is not None:
        return [*routes.values(), alternate]
    return list(routes.values())


def add_routes(base, entries):
    if not entries:
        return {"modules_parsed": 0}
    focal_paths = {Path(entry["path"]) for entry in entries}
    paths = base_paths(base, focal_paths)
    nodes, edges, parsed = reverse_calls(base, paths)
    for entry in entries:
        owner, _, name = entry["focal"]["symbol"].rpartition(".")
        focal = (Path(entry["path"]), owner or None, name)
        entry["possible_routes"] = [
            [{**signature(key[1], nodes[key]), "path": key[0].as_posix(), "call_line": line}
             for key, line in route]
            for route in entry_routes(focal, edges)
        ]
    entries.sort(key=lambda entry: not bool(entry["possible_routes"]))
    return {"modules_considered": len(paths), "modules_parsed": parsed, "maximum_route_depth": MAX_DEPTH}
