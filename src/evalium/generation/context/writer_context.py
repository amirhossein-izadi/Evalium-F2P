"""Bounded repair evidence from the submitted draft and pre-PR tests."""
import ast
import builtins
import keyword
import json
import re

from ...scoring.evaluation import screening_verdict
from .access_context import GROUNDED_WRITER_MODES, ROUTE_MODES, access_hints
from ..tools.base_examples import BaseExamples, FindBaseExamples


def draft_context(base, issue, patch, changed_paths, *, head=None, access_mode=True, sandbox=None,
                  traced_setup=False):
    """Select one cited base-test call before the shared draft's first dispatch."""
    search = BaseExamples(base, changed_paths)
    access = {}
    public_callers = []
    if head is not None:
        access = access_hints(base, head, changed_paths, mode=access_mode)
        public_callers = [caller["symbol"].rsplit(".", 1)[-1]
                          for entry in access["entries"] for caller in entry["possible_callers"]]
        if access_mode in ROUTE_MODES:
            route_names = [route[0]["symbol"].rsplit(".", 1)[-1]
                           for entry in access["entries"] for route in entry["possible_routes"]]
            public_callers = [*route_names, *public_callers]
        if access_mode == "dynamic":
            from .access_context import executed_access

            if sandbox is None:
                raise ValueError("Dynamic context requires a base sandbox")
            access["kind"] = "dynamic_base_access"
            access["trace"] = executed_access(sandbox, access)
            observed = [frame["symbol"] for route in access["trace"]["routes"] for frame in route[:-1]
                        if not frame["symbol"].startswith(("test_", "_"))]
            public_callers = [*observed, *public_callers]
    # Prefer an API identified independently by the issue and changed source.
    issue_calls = re.findall(r"(?<!\w)([A-Za-z]\w{1,79})[ \t]*\(", issue)
    declarations = []
    for line in patch.splitlines():
        if line.startswith("@@"):
            fragment = line.rsplit("@@", 1)[-1]
        elif line.startswith(("+", " ")):
            fragment = line[1:]
        else:
            continue
        declaration = re.match(r"\s*(?:async\s+def|def|class)\s+([A-Za-z]\w{1,79})\b", fragment)
        if declaration:
            declarations.append(declaration[1])
    shared = [name for name in declarations if re.search(rf"\b{re.escape(name)}\b", issue)]
    if access_mode in ROUTE_MODES:
        symbols = dict.fromkeys([*shared, *issue_calls[:1], *public_callers, *issue_calls, *declarations])
    else:
        symbols = dict.fromkeys([*public_callers, *shared, *issue_calls, *declarations])
    generic = {"get", "set", "run", "main", "call", "test", "setup", "update", "copy", "append"}
    queries = [name for name in symbols if name not in generic and not hasattr(builtins, name)
               and not keyword.iskeyword(name) and not name.startswith("test_")][:2]
    evidence = {"revision": "base", "status": "no_public_api" if not queries else "no_cited_call",
                "queries": []}
    if head is not None:
        evidence["access"] = access
    if traced_setup:
        from .access_context import executed_access
        from .trace_selection import select_traced_setup

        if sandbox is None or head is None or access_mode not in {"grounded_v3", "dynamic"}:
            raise ValueError("traced_setup requires grounded_v3 or dynamic base sandbox access")
        trace = access["trace"] if access_mode == "dynamic" else executed_access(sandbox, access)
        evidence["traced_setup"] = select_traced_setup(search, trace, sandbox, access)
    if access_mode in GROUNDED_WRITER_MODES:
        from ..tools.call_examples import call_examples

        for name in queries:
            result = call_examples(search, name)
            evidence["queries"].append({"symbol": name, "status": result["status"],
                                        "scanned_files": result["scanned_files"]})
            if result["matches"]:
                match = next((item for item in result["matches"] if item["match"] == "import_binding"),
                             result["matches"][0])
                return {**evidence, "status": "found", "example": match}
        return evidence
    for name in queries:
        query = FindBaseExamples(query=name + "(", corpus="tests", context_lines=1)
        result = json.loads(search(query).payload)
        evidence["queries"].append({"symbol": name, "status": result["status"]})
        for match in result["matches"]:
            if not search.is_call_example(match, name):
                continue
            match["base_setup"] = search.setup_evidence(match)[:1]
            return {**evidence, "status": "found", "example": match}
    return evidence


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
            setup = search.setup_evidence(match)
            if setup:
                match["base_setup"] = setup
                info["setup_guidance"] = ("Use cited imports or fixture setup as pre-PR usage evidence. "
                                          "A standalone unittest must construct its own inputs; "
                                          "keep the expected behavior grounded in the issue.")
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
