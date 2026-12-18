"""Recover one pre-PR test actually observed calling a changed definition."""

import ast
from itertools import chain
from pathlib import Path

from .access_context import FUNCTION
from ..tools.base_examples import _fixture_defs, corpus_for

SOURCE_CHARS = 3600
MAX_DEPENDENCIES = 6


def _first(node):
    return min((d.lineno for d in getattr(node, "decorator_list", ())), default=node.lineno)


def _caller(module, frame):
    for owner in (module, *(n for n in module.body if isinstance(n, ast.ClassDef))):
        for node in owner.body:
            if isinstance(node, FUNCTION) and node.name == frame["symbol"] and _first(node) == frame["line"]:
                return owner, node
    return None


def _dependencies(search, path, module, lines, owner, test):
    """Cite same-file setup and nearest visible fixture declarations without importing them."""
    arguments = {a.arg for a in [*test.args.args, *test.args.kwonlyargs]} - {"self", "cls"}
    used = {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}
    fixtures = arguments & used
    for relative in [path, *(p / "conftest.py" for p in list(path.parents)[:4])]:
        if not fixtures:
            break
        parsed = (module, lines) if relative == path else search._setup_module(relative)
        if parsed:
            for name, definition, _ in _fixture_defs(parsed[0]):
                if name in fixtures:
                    fixtures.remove(name)
                    yield "fixture", relative, parsed[1], definition

    if owner is not module:
        methods = {n.attr for n in ast.walk(test) if isinstance(n, ast.Attribute)
                   and isinstance(n.value, ast.Name) and n.value.id in {"self", "cls"}}
        for node in owner.body:
            if not isinstance(node, FUNCTION) or node is test:
                continue
            if node.name in {"setUp", "setUpClass", "setup_method", "setup_class"}:
                yield "setup", path, lines, node
            elif node.name in methods:
                yield "helper", path, lines, node
    for node in module.body:
        if isinstance(node, FUNCTION) and node is not test and node.name in used - arguments:
            yield "helper", path, lines, node
        elif isinstance(node, (ast.ImportFrom, ast.Import)) and any(
            (alias.asname or alias.name.split(".")[0]) in used for alias in node.names
        ):
            yield "import", path, lines, node


def _context(search, path, parsed, owner, test, route):
    module, lines = parsed
    blocks = []
    remaining = SOURCE_CHARS
    omitted = 0
    caller = ("caller", path, lines, test)
    dependencies = _dependencies(search, path, module, lines, owner, test)
    for kind, source, body, node in chain([caller], dependencies):
        start = _first(node)
        text = "\n".join(body[start - 1:node.end_lineno])
        block = dict(kind=kind, path=source.as_posix(), start_line=start, end_line=node.end_lineno)
        if len(text) > remaining or len(blocks) >= MAX_DEPENDENCIES + 1:
            if kind == "caller":
                return {"status": "caller_too_large", "reference": block, "hint": "Use read_source on base."}
            omitted += 1
            continue
        blocks.append({**block, "source": text})
        remaining -= len(text)
    return {"status": "found", "route": route, "blocks": blocks, "omitted_dependencies": omitted,
            "use": "The caller ran on base. Dependencies are static setup hints. Derive expectations from the issue."}


def traced_setup_context(search, trace):
    """A passing base trace identifies the caller. Missing evidence leaves ordinary retrieval intact."""
    base = {"revision": "base"}
    if trace["status"] != "found":
        return {**base, "status": trace["status"]}
    if trace["focus_scope"] != "changed_base_definition":
        return {**base, "status": "no_exact_focal"}
    fallback = {"status": "no_test_caller"}
    seen = set()
    for route in sorted(trace["routes"], key=len):
        if len(route) < 2:
            continue
        frame = route[0]
        path = Path(frame["path"])
        if (not frame["symbol"].startswith("test_") or path.is_absolute()
                or any(part.startswith(".") for part in path.parts) or corpus_for(path) != "tests"):
            continue
        identity = (path, frame["line"], frame["symbol"])
        if identity in seen:
            continue
        seen.add(identity)
        parsed = search._setup_module(path)
        if not parsed or not (caller := _caller(parsed[0], frame)):
            continue
        result = _context(search, path, parsed, *caller, route)
        if result["status"] == "found":
            return {**base, **result}
        fallback = result
    return {**base, **fallback}
