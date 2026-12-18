"""Automatic writer tool. Check setup in isolation without spending a model turn."""

import ast
import json
import re
from pathlib import Path

from ...artifacts import sha
from ..context.access_routes import dotted_name
from .base_examples import BaseExamples, FindBaseExamples


def _public(name):
    return isinstance(name, str) and len(name) <= 120 and all(
        part.isidentifier() and not part.startswith("_") for part in name.split(".")
    )


def _base_examples(sandbox, symbol, binding):
    """Find the actual imports and test superclass used around a base call."""
    search = BaseExamples(sandbox.case.base, sorted(sandbox.changed))
    query = FindBaseExamples(query=symbol + "(", corpus="tests", context_lines=0)
    results = json.loads(search(query).payload)
    citations = []
    for hit in results["matches"]:
        parsed = search._setup_module(Path(hit["path"]))
        if parsed is None:
            continue
        tree, _ = parsed
        line = hit["line"]
        if not any(isinstance(node, ast.Call) and node.func.end_lineno == line
                   and dotted_name(node.func) == symbol for node in ast.walk(tree)):
            continue
        item = {"base_path": hit["path"], "line": line}
        classes = [c for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.lineno < line <= c.end_lineno]
        if classes:
            cls = max(classes, key=lambda c: c.lineno)
            item["test_bases"] = [name for b in cls.bases if _public(name := dotted_name(b))][:3]
        for node in tree.body:
            if (isinstance(node, ast.ImportFrom) and not node.level and _public(node.module)
                    and any(alias.name == binding and not alias.asname for alias in node.names)):
                item.update(module=node.module, import_line=node.lineno)
                break
        if not any(all(old.get(k) == item.get(k) for k in ("base_path", "module", "test_bases"))
                   for old in citations):
            citations.append(item)
    return {"matches": citations, "search": results["status"]}


def _fixture_declarations(tree, message):
    """A missing registration may be named in a class-level fixture list."""
    mentions = set(re.findall(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", message))
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for stmt in cls.body:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and _public(stmt.targets[0].id)
                    and isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set))):
                continue
            if any(isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value in mentions
                   for v in stmt.value.elts):
                yield {"setting": stmt.targets[0].id, "line": stmt.lineno}


def _probe_result(row, tree):
    """Expose the reason and location only. Never echo exception values."""
    result = {"status": row["status"]}
    exc = row.get("exception")
    if _public(exc):
        result["exception"] = exc
    if isinstance(row.get("test_line"), int):
        result["line"] = row["test_line"]
    message = (row.get("detail") or "").strip().split("\n")[-1].lower()
    if row["status"] == "fixture_error" and any(phrase in message for phrase in (
        "not installed", "not registered", "unregistered", "subset of installed", "unknown plugin"
    )):
        result["blocker"] = "unavailable_fixture"
        result["declarations"] = list(_fixture_declarations(tree, message))[:4]
    elif "transaction" in message and any(term in message for term in ("atomic", "cannot", "constraint")):
        result["blocker"] = "transaction_conflict"
    elif "no such table" in message:
        result["blocker"] = "missing_table"
    return result


def check_prerequisites(sandbox, source, evidence):
    """Use prior executions, then at most one additional probe per revision."""
    report = {"candidate": sha(source.encode()), "kind": evidence["kind"]}
    if evidence["kind"] not in {"missing_binding", "lifecycle", "file", "storage", "runtime", "call_contract"}:
        return {**report, "status": "not_applicable"}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return {**report, "status": "unparseable"}
    line = evidence.get("test_line")
    name = evidence.get("missing")
    if evidence["kind"] == "file":
        command = any(isinstance(call, ast.Call) and call.lineno == line
                      and (dotted_name(call.func) or "").split(".")[-1] in {
                          "run", "call", "check_call", "check_output", "Popen"
                      }
                      and call.args and isinstance(call.args[0], (ast.Tuple, ast.List))
                      and call.args[0].elts and isinstance(call.args[0].elts[0], ast.Constant)
                      and call.args[0].elts[0].value == name for call in ast.walk(tree))
        return {**report, "status": "observed_missing_command" if command and name else "observed_missing_file"}
    if evidence["kind"] == "lifecycle":
        probe = source
    else:
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.lineno == line]
        symbols = [s for call in calls if _public(s := dotted_name(call.func))
                   and (not name or s.split(".")[0] == name)]
        if not symbols:
            return {**report, "status": "no_cited_call"}
        symbol = symbols[0]
        examples = _base_examples(sandbox, symbol, name)
        report.update(call=symbol, **examples)
        if evidence["kind"] != "missing_binding" or not _public(name) or "." in name:
            return {**report, "status": "base_examples"}
        modules = {m["module"] for m in examples["matches"] if "module" in m}
        if len(modules) != 1 or any(
            isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load)
            or isinstance(n, ast.arg) and n.arg == name
            or isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) in {name, "*"}
            for n in ast.walk(tree)
        ):
            return {**report, "status": "uncertain_binding"}
        # Insert only at a statement boundary. Probe line numbers refer to the copy.
        if (not line or len(source.splitlines()) < line
                or not any(isinstance(n, (ast.With, ast.Expr)) and n.lineno == line for n in ast.walk(tree))
                or not source.splitlines()[line - 1].lstrip().startswith(("with ", name + "."))):
            return {**report, "status": "unsafe_insertion"}
        statement = f"from {modules.pop()} import {name}"
        report["trial_import"] = statement
        lines = source.splitlines(keepends=True)
        text = lines[line - 1]
        lines.insert(line - 1, text[:len(text) - len(text.lstrip())] + statement + "\n")
        probe = "".join(lines)
        try:
            ast.parse(probe)
        except (SyntaxError, ValueError, RecursionError):
            return {**report, "status": "unsafe_insertion"}
    report["probe_sha256"] = sha(probe.encode())
    report["observed"] = {
        side: _probe_result(sandbox.observe(side, probe.encode(), "prerequisites"), tree)
        for side in ("base", "head")
    }
    return {**report, "status": "diagnostic_only"}
