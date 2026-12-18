"""Retrieve cited API invocations from statically parsed base tests."""

import ast
from pathlib import Path

from ..context.access_context import FUNCTION, calls_in
from ..context.access_routes import dotted_name, imports, shadowed_names
from .pagination import block_lines

MAX_TEST_FILES = 160
MAX_MATCHES = 4


def call_examples(search, symbol, *, path=None):
    paths = search.files["tests"]
    if path is not None:
        if path not in paths:
            return _result("path_outside_corpus", [], 0, 0)
        paths = [path]
    if any(not part.isidentifier() for part in symbol.split(".")):
        return _result("invalid_symbol", [], 0, 0)
    matches = []
    terminal = symbol.rsplit(".", 1)[-1]
    local_class = "." in symbol and symbol.split(".", 1)[0][:1].isupper()
    scanned = skipped = 0
    for name in paths[:MAX_TEST_FILES]:
        relative = Path(name)
        parsed = search._setup_module(relative)
        if parsed is None:
            skipped += 1
            continue
        scanned += 1
        tree, lines = parsed
        bindings = imports(tree, relative)
        for test in ast.walk(tree):
            if not isinstance(test, FUNCTION) or not test.name.startswith("test"):
                continue
            shadows = shadowed_names(test)
            for call in calls_in(test):
                if isinstance(call.func, ast.Attribute) and call.func.attr != terminal:
                    continue
                resolved, imported = _call_name(call.func, bindings, shadows, test, call.lineno)
                if resolved is None:
                    continue
                if not (resolved == symbol or "." not in symbol and resolved.rsplit(".", 1)[-1] == symbol
                        or local_class and imported and resolved.endswith("." + symbol)):
                    continue
                first = call.lineno
                invocation = ast.unparse(call)
                match = {"path": name, "line": first, "start_line": first, "end_line": call.end_lineno,
                         **block_lines(lines, first, call.end_lineno, max_lines=4, width=180),
                         "test": test.name, "symbol": resolved,
                         "match": "import_binding" if imported else "name_match"}
                if len(invocation) <= 260:
                    match["invocation"] = invocation
                else:
                    match.update(invocation=None, invocation_truncated=True, invocation_total_chars=len(invocation))
                match["local_setup"] = _local_setup(test, call, lines)
                setup = search.setup_evidence(match)
                for assignment in match["local_setup"]:
                    for citation in search.setup_evidence({"path": name, "line": assignment["line"]}):
                        if citation not in setup:
                            setup.append(citation)
                match["base_setup"] = setup[:3]
                matches.append(match)
                if len(matches) == MAX_MATCHES:
                    return _result("result_limit", matches, scanned, skipped)
    status = "scan_limit" if len(paths) > MAX_TEST_FILES else "exhausted"
    return _result(status, matches, scanned, skipped)


def _call_name(function, bindings, shadows, test, line):
    raw = dotted_name(function)
    if raw is None and isinstance(function, ast.Attribute):
        if isinstance(function.value, ast.Call):
            constructor, imported = _call_name(function.value.func, bindings, shadows, test, line)
            if imported:
                return constructor + "." + function.attr, True
        return function.attr, False
    if raw is None:
        return None, False
    root, _, suffix = raw.partition(".")
    if root in shadows and suffix:
        target = _constructed_receiver(test, root, line, bindings, shadows)
        if target:
            return target + "." + suffix, True
    if root not in bindings or root in shadows:
        return raw, False
    return ".".join(filter(None, (bindings[root], suffix))), True


def _constructed_receiver(test, name, line, bindings, shadows):
    """Resolve a single straight-line binding to an imported constructor."""
    stores = [node for node in ast.walk(test) if isinstance(node, ast.Name)
              and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id == name]
    if len(stores) != 1:
        return None
    for statement in test.body:
        if statement.end_lineno >= line:
            break
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        if stores[0] not in targets or not isinstance(statement.value, ast.Call):
            continue
        constructor = dotted_name(statement.value.func)
        if constructor:
            root, _, suffix = constructor.partition(".")
            target = ".".join(filter(None, (bindings.get(root, ""), suffix)))
            if root in bindings and root not in shadows and target.rsplit(".", 1)[-1][:1].isupper():
                return target
    return None


def _local_setup(test, call, lines):
    """Cite recent straight-line assignments to inputs used by the invocation."""
    names = {node.id for node in ast.walk(call) if isinstance(node, ast.Name)}
    assignments = []
    for stmt in reversed(test.body):
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.end_lineno >= call.lineno:
            continue
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        if any(isinstance(target, ast.Name) and target.id in names for target in targets):
            assignments.append({"line": stmt.lineno, "end_line": stmt.end_lineno,
                                **block_lines(lines, stmt.lineno, stmt.end_lineno, max_lines=3, width=160)})
            if len(assignments) == 2:
                break
    return list(reversed(assignments))


def _result(status, matches, scanned, skipped):
    return {"revision": "base", "corpus": "tests", "status": status,
            "scanned_files": scanned, "skipped_files": skipped, "matches": matches}
