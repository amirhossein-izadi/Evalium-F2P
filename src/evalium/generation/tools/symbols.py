"""Look up Python declarations without importing anything from the target repo."""

import ast
from collections import deque
from functools import lru_cache
from itertools import islice
from pathlib import Path

from ..context.access_context import definitions, large_source_reference, read_module_result, signature
from ..context.access_routes import base_paths, imports, module_name
from .base_examples import corpus_for
from .pagination import read_rows, source_excerpt

MAX_MATCHES = 4
MAX_LOOKUPS = 64


def production_path(path):
    return (
        path.suffix == ".py"
        and not path.is_absolute()
        and not any(part.startswith(".") for part in path.parts)
        and path.name not in {"conftest.py", "pytest_plugins.py", "test.py"}
        and corpus_for(path) is None
    )


def _base_helper(path):
    # Identical scope to base line reads. Never add these files to head or nearby discovery.
    return (not path.is_absolute() and not any(part.startswith(".") for part in path.parts)
            and corpus_for(path) == "tests")


def _package_root(base, path):
    """Infer an import root only from a continuous chain of base package markers."""
    folder = path.parent
    while folder.parts:
        marker = base / folder / "__init__.py"
        try:
            if marker.resolve() != marker or not marker.is_file():
                break
        except (OSError, RuntimeError):
            return None
        folder = folder.parent
    return folder if folder != path.parent else None


def _module_paths(symbol, roots):
    parts = symbol.split(".")
    for end in range(len(parts) - 1, 0, -1):
        module = Path(*parts[:end])
        for prefix in roots:
            yield prefix / module.with_suffix(".py")
            yield prefix / module / "__init__.py"


class SymbolIndex:
    """Use qualified modules directly and bound the fallback to nearby modules."""

    def __init__(self, base, head, allowed, preferred=(), *, class_summaries=False):
        self.class_summaries = class_summaries
        self.roots = {"base": Path(base).resolve(), "head": Path(head).resolve()}
        self.allowed = {Path(path) for path in allowed if production_path(Path(path))}
        self.preferred = {Path(path) for path in preferred if production_path(Path(path))}
        anchors = sorted(self.preferred or self.allowed)[:MAX_LOOKUPS]
        inferred = {_package_root(self.roots["base"], path) for path in anchors}
        self._prefixes = (Path(), Path("src"), *sorted(inferred - {None, Path(), Path("src")}))
        self._module = lru_cache(maxsize=MAX_LOOKUPS)(self._read_module)
        self._nearby = lru_cache(maxsize=2)(self._nearby)

    def _read_module(self, revision, path):
        if revision == "head" and path not in self.allowed:
            return None, None
        if not production_path(path) and not (revision == "base" and _base_helper(path)):
            return None, None
        return read_module_result(self.roots[revision], path)

    def base_module(self, path):
        """Apply the same base-only visibility and AST size limits as symbol lookup."""
        return self._module("base", path)

    def lookup(self, symbol, *, revision="base", path=None, include_body=True):
        if any(not part.isidentifier() for part in symbol.split(".")):
            return {"revision": revision, "status": "invalid_symbol", "matches": []}
        if path is not None and (
            (revision == "head" and Path(path) not in self.allowed)
            or (revision == "base" and not (production_path(Path(path)) or _base_helper(Path(path))))
        ):
            return {"revision": revision, "status": "path_outside_source_scope", "matches": []}
        matches, seen_paths, seen_queries = [], set(), set()
        unindexed = {}
        hints = []
        queries = deque([symbol])
        remaining = MAX_LOOKUPS
        while queries and remaining and len(matches) < MAX_MATCHES:
            query = queries.popleft()
            if query in seen_queries:
                continue
            seen_queries.add(query)
            for relative, local_name in self._paths(query, revision, path):
                if remaining == 0 or len(matches) == MAX_MATCHES or (local_name and queries):
                    break
                remaining -= 1
                tree, size = self._module(revision, relative)
                if size is not None and relative not in unindexed:
                    unindexed[relative] = large_source_reference(relative, revision, size)
                if tree is None:
                    continue
                module = module_name(relative)
                bound = query.removeprefix(module + ".") if module else query
                if bound == query and "." in query:
                    prefix = _package_root(self.roots["base"], relative)
                    if prefix and prefix.parts:
                        package = module_name(relative.relative_to(prefix))
                        bound = query.removeprefix(package + ".")
                if not local_name and bound == query:
                    continue
                for node in _declarations(tree, bound):
                    key = (relative, node["line"])
                    if key not in seen_paths and len(matches) < MAX_MATCHES:
                        seen_paths.add(key)
                        matches.append({"path": relative.as_posix(), **node})
                if not matches and (path is not None or bound != query) and len(hints) < MAX_MATCHES:
                    hint = _definition_hint(tree, relative, bound)
                    if hint and hint not in hints:
                        hints.append(hint)
                if path is None and not matches and bound != query:
                    alias, _, tail = bound.partition(".")
                    target = imports(tree, relative).get(alias)
                    if target and target != alias:
                        queries.append(target + ("." + tail if tail else ""))
            if matches:
                break
        if include_body:
            for match in matches:
                summary = self._class_summary(revision, match) if self.class_summaries else None
                if summary is None:
                    match.update(self._excerpt(revision, match))
                else:
                    match.update(summary)
        status = ("ambiguous" if len(matches) > 1 else "found") if matches else (
            "lookup_limit" if remaining == 0 else "not_found"
        )
        result = {"revision": revision, "status": status, "matches": matches}
        if hints and not matches:
            result["definition_hints"] = hints
        if unindexed:
            if status == "not_found":
                result["status"] = "index_size_limit"
            result.update(unindexed_sources=list(islice(unindexed.values(), MAX_MATCHES)),
                          unindexed_source_count=len(unindexed),
                          read_source_hint="Read unindexed files by path and revision with read_source.")
        return result

    def _paths(self, query, revision, path):
        if path is not None:
            yield Path(path), True
            return
        qualified = tuple(dict.fromkeys(_module_paths(query, self._prefixes)))
        yield from ((candidate, False) for candidate in qualified)
        if query.count(".") <= 1:
            # Class.method is also accepted as a local symbol in nearby modules.
            yield from ((candidate, True) for candidate in self._nearby(revision) if candidate not in qualified)

    def _nearby(self, revision):
        if revision == "head":
            return sorted(self.allowed, key=lambda path: (path not in self.preferred, path))
        anchors = self.preferred or self.allowed
        return base_paths(self.roots["base"], anchors) if anchors else ()

    def _class_summary(self, revision, match):
        from .class_view import class_view

        relative = Path(match["path"])
        tree, _ = self._module(revision, relative)
        if tree is not None:
            node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.lineno == match["line"]), None)
            if node is not None:
                return class_view(self.roots[revision] / relative, node)
        return None

    def _excerpt(self, revision, match):
        path = self.roots[revision] / match["path"]
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                start, end = match["line"], match["end_line"]
                count = 1 if match.get("source_kind") == "class_header" else min(12, end - start + 1)
                return source_excerpt(read_rows(stream, start, count), start=start, count=count, end_line=end)
        except OSError:
            return {"source": "", "source_truncated": True, "next_start": match["line"]}


def _definition_hint(tree, path, name):
    """Cite static leads, without claiming a dynamic binding or executing target code."""
    alias, _, member = name.partition(".")
    target = imports(tree, path).get(alias)
    if target and target != alias:
        return {"kind": "import", "path": path.as_posix(),
                "try_symbol": target + ("." + member if member else "")}
    if not member or "." in member:
        return None
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    node = classes.get(alias)
    visited = set()
    while node and node.name not in visited and len(node.bases) == 1 and isinstance(node.bases[0], ast.Name):
        visited.add(node.name)
        node = classes.get(node.bases[0].id)
        if node:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == member:
                    return {"kind": "possible_inherited_method", "path": path.as_posix(),
                            "line": child.lineno, "try_symbol": f"{node.name}.{member}"}
    return None


def _declarations(tree, name):
    for owner, node in definitions(tree.body):
        description = signature(owner, node)
        if description["symbol"] == name or ("." not in name and node.name == name):
            yield {**description, "end_line": node.end_lineno}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            constructor = next((child for _, child in definitions(node.body, node.name)
                                if child.name == "__init__"), None)
            description = signature(node.name, constructor) if constructor else {"signature": f"class {node.name}"}
            yield {
                **description, "symbol": node.name, "line": node.lineno, "end_line": node.end_lineno,
                "source_kind": "class_header",
                **({"signature_line": constructor.lineno} if constructor else {}),
            }
