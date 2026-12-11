"""Look up Python declarations without importing anything from the target repo."""

import ast
from collections import deque
from functools import lru_cache
from itertools import islice
from pathlib import Path

from ..access_context import definitions, large_source_reference, read_module_result, signature
from ..access_routes import base_paths, imports, module_name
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


def _module_paths(symbol):
    parts = symbol.split(".")
    for end in range(len(parts) - 1, 0, -1):
        module = Path(*parts[:end])
        for prefix in (Path(), Path("src")):
            yield prefix / module.with_suffix(".py")
            yield prefix / module / "__init__.py"


class SymbolIndex:
    """Use qualified modules directly and bound the fallback to nearby modules."""

    def __init__(self, base, head, allowed, preferred=(), *, class_summaries=False):
        self.class_summaries = class_summaries
        self.roots = {"base": Path(base).resolve(), "head": Path(head).resolve()}
        self.allowed = {Path(path) for path in allowed if production_path(Path(path))}
        self.preferred = {Path(path) for path in preferred if production_path(Path(path))}
        self._module = lru_cache(maxsize=MAX_LOOKUPS)(self._read_module)
        self._nearby = lru_cache(maxsize=2)(self._nearby)

    def _read_module(self, revision, path):
        if not production_path(path) or (revision == "head" and path not in self.allowed):
            return None, None
        return read_module_result(self.roots[revision], path)

    def lookup(self, symbol, *, revision="base", path=None, include_body=True):
        if any(not part.isidentifier() for part in symbol.split(".")):
            return {"revision": revision, "status": "invalid_symbol", "matches": []}
        if path is not None and (
            not production_path(Path(path)) or revision == "head" and Path(path) not in self.allowed
        ):
            return {"revision": revision, "status": "path_outside_source_scope", "matches": []}
        matches, seen_paths, seen_queries = [], set(), set()
        unindexed = {}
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
                if not local_name and bound == query:
                    continue
                for node in _declarations(tree, bound):
                    key = (relative, node["line"])
                    if key not in seen_paths and len(matches) < MAX_MATCHES:
                        seen_paths.add(key)
                        matches.append({"path": relative.as_posix(), **node})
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
        qualified = tuple(dict.fromkeys(_module_paths(query)))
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
