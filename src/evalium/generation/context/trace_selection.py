"""Find real base callers independently of the stability panel."""
import ast
from pathlib import Path

from ...repository.panels import rank_files, retarget, selectors
from .access_context import executed_access
from .trace_context import traced_setup_context

MAX_TRACES = 3
MAX_SOURCES = 160


def _calls(node):
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            yield getattr(call.func, "id", None) or getattr(call.func, "attr", None)


def _tests(tree):
    for top in tree.body:
        if isinstance(top, ast.ClassDef):
            for item in top.body:
                if isinstance(item, ast.FunctionDef):
                    yield (top.name, item.name), item
        elif isinstance(top, ast.FunctionDef):
            yield (top.name,), top


def candidate_panels(search, sandbox, access):
    original = sandbox.native_panel
    task = sandbox.case.instance
    row = dict(repo=task.repo, problem_statement=task.issue, patch=sandbox.case.patch)
    weights = {}
    for entry in access["entries"]:
        for item in [entry["focal"], *entry["possible_callers"]]:
            for symbol in item["symbol"].split("."):
                if len(symbol) > 2 and not symbol.startswith("__"):
                    weights[symbol] = max(weights.get(symbol, 0), 3 if item is entry["focal"] else 1)
    if not weights:
        return
    ranked = []
    for index, path in enumerate(rank_files(row, search.files["tests"])[:MAX_SOURCES]):
        parsed = search._setup_module(Path(path))
        if not parsed:
            continue
        tree, lines = parsed
        hits = {}
        for names, node in _tests(tree):
            if not names[-1].startswith("test_"):
                continue
            found = weights.keys() & set(_calls(node))
            if found:
                hits["::".join((path, *names))] = sum(weights[s] for s in found)
        if hits:
            for target in selectors(path, "\n".join(lines), row):
                if target in hits and target != original["target"]:
                    ranked.append((-hits[target], index, target))
    for _, _, target in sorted(ranked):
        try:
            option = retarget(original, target)
        except ValueError:
            continue
        if option:
            yield option


def select_traced_setup(search, trace, sandbox, access):
    result = traced_setup_context(search, trace)
    if (result["status"] not in {"no_observed_path", "no_test_caller", "caller_too_large"}
            or trace.get("focus_scope") != "changed_base_definition"
            or not (sandbox.native_panel or {}).get("target")):
        return result
    attempts = [{"target": sandbox.native_panel["target"], "status": result["status"]}]
    for option in candidate_panels(search, sandbox, access):
        observed = executed_access(sandbox, access, panel=option)
        evidence = traced_setup_context(search, observed)
        attempts.append({"target": option["target"], "status": evidence["status"]})
        if evidence["status"] == "found":
            result = evidence
            break
        if len(attempts) > MAX_TRACES or observed["status"] in {"timeout", "unsupported_runner"}:
            break
    return {**result, "attempts": attempts}
