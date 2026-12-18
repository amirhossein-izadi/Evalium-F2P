"""Static, base-only API evidence for a missed execution route."""
import ast
import json
import re
from pathlib import Path

from .access_context import definitions, read_module, signature
from .access_routes import dotted_name, imports, module_name, shadowed_names
from ..tools.base_examples import BaseExamples
from ..tools.symbols import SymbolIndex, production_path


def _resolve(expr, bindings):
    name = dotted_name(expr)
    if name:
        root, _, tail = name.partition(".")
        if root in bindings:
            return ".".join(filter(None, (bindings[root], tail)))
    return None


def _issue_calls(issue):
    blocks = re.findall(r"(?im)^ *\x60{3}(?:python|py)?[ \t]*\n(.*?)^ *\x60{3}", issue.replace("\r\n", "\n"), re.S)
    for block in blocks[:4]:
        try:
            tree = ast.parse(block)
        except (ValueError, SyntaxError, RecursionError):
            continue
        bindings = imports(tree, Path("example.py"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bindings.pop(node.id, None)
        calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)),
                       key=lambda n: (n.lineno, n.col_offset))
        for call in calls:
            if name := _resolve(call.func, bindings):
                yield name


def _declaration(owner, method):
    result = signature(owner, method)
    if method.returns:
        result["returns"] = ast.unparse(method.returns)
    doc = (ast.get_docstring(method) or "").partition("\n")[0]
    if 0 < len(doc) <= 180:
        result["summary"] = doc
    return result


def _loads(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _chains(function, bindings, receivers, methods):
    """Keep only stand-alone public usage, optionally with a preceding factory call."""
    bindings = {k: v for k, v in bindings.items() if k not in shadowed_names(function)}
    for i, stmt in enumerate(function.body):
        if not isinstance(stmt, (ast.Assign, ast.Expr)) or not isinstance(stmt.value, ast.Call):
            continue
        call, chain = stmt.value, []
        while isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Call):
            chain.insert(0, call.func.attr)
            call = call.func.value
        if not chain or len(chain) > 3 or not set(chain) <= methods.keys():
            continue
        if _resolve(call.func, bindings) not in receivers:
            continue
        # No fixture dependencies, assertions, checks, or expected results.
        statements = [stmt]
        missing = _loads(stmt) - bindings.keys()
        if missing:
            prev = function.body[i - 1] if i else None
            if (not isinstance(prev, ast.Assign) or len(prev.targets) != 1
                    or not isinstance(prev.targets[0], ast.Name) or missing != {prev.targets[0].id}
                    or not isinstance(prev.value, ast.Call) or not _loads(prev) <= bindings.keys()):
                continue
            statements.insert(0, prev)
        if any((isinstance(n, ast.Attribute) and n.attr.startswith(("_", "assert")))
               or isinstance(n, (ast.Compare, ast.Lambda, ast.NamedExpr))
               for s in statements for n in ast.walk(s)):
            continue
        code = "\n".join(ast.unparse(s) for s in statements)
        if len(code) <= 360:
            names = set.union(*map(_loads, statements)) & bindings.keys()
            yield chain, {"line": statements[0].lineno, "setup": code,
                          "bindings": {name: bindings[name] for name in sorted(names)}}


def _usage(base, path, public, cls, methods):
    receivers = {public, f"{module_name(path)}.{cls.name}"}
    options = []
    for name in BaseExamples(base, [path]).files["tests"][:8]:
        tree = read_module(base, Path(name))
        if tree is None:
            continue
        bindings = imports(tree, Path(name))
        if not receivers.intersection(bindings.values()):
            continue
        for _, test in definitions(tree.body):
            if not test.name.startswith("test_"):
                continue
            for chain, example in _chains(test, bindings, receivers, methods):
                end = methods[chain[-1]].returns
                distinct = end and ast.unparse(end).strip("'\"") not in {cls.name, "Self", "None"}
                rank = (not distinct, "\n" not in example["setup"], len(example["setup"]))
                options.append((rank, chain, {"path": name, **example}))
    return min(options, key=lambda item: item[0], default=(None, [], None))[1:]


def _contract(base, index, public):
    result = index.lookup(public, include_body=False)
    if result["status"] != "found":
        return None
    match, = result["matches"]
    path = Path(match["path"])
    if not production_path(path):
        return None
    tree = read_module(base, path)
    if tree is None:
        return None
    record = {"public_call": public, "path": str(path), "line": match["line"]}
    if match.get("source_kind") != "class_header":
        for owner, node in definitions(tree.body):
            if node.lineno == match["line"]:
                return {**record, "declaration": _declaration(owner, node)}
        return None
    cls = next(n for n in tree.body if n.lineno == match["line"])
    methods = {node.name: node for _, node in definitions(cls.body, cls.name) if not node.name.startswith("_")}
    chain, example = _usage(base, path, public, cls, methods)
    if not example:
        return None
    return {**record, "example": example,
            "methods": [_declaration(cls.name, methods[m]) for m in dict.fromkeys(chain)]}


def api_contracts(base, issue, targets):
    """Prefer the issue reproduction, then public methods on changed receivers."""
    names = list(dict.fromkeys(_issue_calls(issue)))[:4]
    for target in targets:
        symbol = target["symbol"].partition(".")[2]
        if symbol and not symbol.startswith("_") and target.get("base_package_bindings"):
            names.append(target["base_package_bindings"][0]["name"] + "." + symbol)
    index = SymbolIndex(base, base, ())
    records = []
    for public in dict.fromkeys(names):
        try:
            record = _contract(base, index, public)
        except RecursionError:
            continue
        if record and len(json.dumps([*records, record])) <= 2400:
            records.append(record)
            if len(records) == 2:
                break
    return records
