"""Bounded repair evidence from the submitted draft and pre-PR tests."""
import ast
import json
import re

from ..evaluation import screening_verdict
from .tools.base_examples import BaseExamples, FindBaseExamples


def repair_context(base, source, draft, *, retrieve=True, changed_paths=()):
    verdict = screening_verdict(draft)
    info = {"screening": verdict, "queries": [], "examples": []}
    observations = draft["observations"]
    if verdict in {"infrastructure_failure", "inconsistent_replays"}:
        return {**info, "action": "Unreliable execution. Keep the original oracle; inspect the runner evidence."}
    failures = [r for r in observations if r["status"] != "passed"]
    broken = verdict in {"invalid_candidate", "fails_on_fixed_revision", "unattributed_failure"}
    if broken and failures:
        failure = next((r for r in failures if r["revision"] == "head"), failures[0])
        info["failure"] = {k: failure.get(k) for k in ("revision", "status", "exception", "test_line")}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return {**info, "action": "Repair the Python syntax at the indicated line and retain the expected behavior.",
                "syntax_line": getattr(exc, "lineno", None)}
    queries = []
    if broken and failures:
        match = re.search(r"cannot import name ['\"]([A-Za-z_]\w*)['\"]", failure.get("detail") or "")
        if match and len(match[1]) <= 113:
            queries.append("import " + match[1])
    # Search actual public calls made by this draft. Resolve import aliases before retrieval.
    imports = {a.asname or a.name: a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for a in node.names}
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in imports:
                names.append(imports[node.func.id])
            elif isinstance(node.func, ast.Attribute) and not node.func.attr.startswith(("assert", "_")):
                names.append(node.func.attr)
    queries.extend(name + "(" for name in names if name.isidentifier() and 1 < len(name) < 120)
    search = BaseExamples(base, changed_paths) if retrieve else None
    for query in (list(dict.fromkeys(queries))[:3] if retrieve else []):
        result = json.loads(search(FindBaseExamples(query=query, corpus="tests", context_lines=2)).payload)
        info["queries"].append({"query": query, "status": result["status"]})
        seen = {(match["path"], match["line"]) for match in info["examples"]}
        match = next((m for m in result["matches"] if (m["path"], m["line"]) not in seen), None)
        if match:
            info["examples"].append(match)
        if len(info["examples"]) == 2:
            break
    if info.get("failure", {}).get("status") == "assertion_failure":
        info["action"] = "Reconcile the head assertion with the issue and public API. Keep valid output variations."
    elif verdict == "passes_on_both":
        info["action"] = "Keep the working setup. Choose an issue-supported input and assertion that distinguish the two revisions."
    elif broken:
        info["action"] = "Repair setup or API invocation using the failure and cited base usage. Preserve the issue expectation."
    else:
        info["action"] = "Use the cited setup and public entry points. Derive the expected behavior from the issue."
    return info
