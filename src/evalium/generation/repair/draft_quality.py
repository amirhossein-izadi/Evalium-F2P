"""Evidence-gated recovery of a shared draft, before any fork sees it."""
import ast
import json
from collections import Counter
from pathlib import Path

from ...artifacts import sha, write_json
from ...scoring.coverage import stable_coverage
from ...scoring.evaluation import screening_verdict
from ..context.access_context import MAX_ENTRIES, MAX_FILES, definitions, read_module
from .failure_repair import repair_evidence
from .policy import RepairPolicy, RuntimeRepair
from ..prompts.rendering import draft_route_guidance, failure_repair_guidance
from ..pipeline.runtime import run_turn
from ..tools.base_examples import corpus_for
from ..tools.submission import SubmitTest


def missing_unittest(source, rows):
    """Repair only the absent test framework, never infer product imports."""
    if Counter(row["revision"] for row in rows) != {"base": 2, "head": 2}:
        return None
    if not all(row["status"] == "load_error" and row.get("exception") == "NameError"
               and row.get("detail", "").rstrip().endswith("NameError: name 'unittest' is not defined")
               for row in rows):
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    framework_lines = {
        base.lineno for cls in tree.body if isinstance(cls, ast.ClassDef) for base in cls.bases
        if isinstance(base, ast.Attribute) and base.attr == "TestCase"
        and isinstance(base.value, ast.Name) and base.value.id == "unittest"
    }
    # The innermost frame must be the submitted class base, not an imported module.
    frames = [row["detail"].rsplit('File "', 1)[-1].splitlines()[0] for row in rows]
    if not any(all(frame == f'/candidate.py", line {line}, in <module>' for frame in frames)
               for line in framework_lines):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and (node.name == "*" or (node.asname or node.name.split(".")[0]) == "unittest"):
            return None
        if isinstance(node, ast.Name) and node.id == "unittest" and not isinstance(node.ctx, ast.Load):
            return None
        if getattr(node, "name", None) == "unittest":
            return None
    # Insert at a statement boundary after a module docstring and future imports.
    for index, node in enumerate(tree.body):
        if index == 0 and ast.get_docstring(tree) is not None:
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        line = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        if node.col_offset or (index and tree.body[index - 1].end_lineno >= line):
            return None
        lines = source.split("\n")
        lines.insert(line - 1, "import unittest")
        fixed = "\n".join(lines)
        return fixed if len(fixed) <= 10000 else None
    return None


def body_reach(draft):
    """Never mistake a missing denominator or intermittent hit for a stable miss."""
    heads = [row for row in draft["observations"] if row["revision"] == "head"]
    if len(heads) < 2 or not all(row.get("test_body_coverage_measured") is True for row in heads):
        return {"status": "unmeasured"}
    coverage = stable_coverage(heads, "test_body_changed_lines")
    if coverage is None:
        return {"status": "unmeasured"}
    eligible = sum(len(row["eligible"]) for row in coverage.values())
    if not eligible:
        return {"status": "no_executable_target"}
    stable = sum(len(row["hit"]) for row in coverage.values())
    observed = any(row["hit"] for head in heads for row in head["test_body_changed_lines"].values())
    return {"eligible": eligible, "stable_hits": stable,
            "status": "hit" if stable else "inconsistent" if observed else "miss"}


def _package_bindings(base, relative):
    """Follow explicit imports and simple aliases in the base package only."""
    from ..context.access_routes import imports, module_name

    path = relative.parent / "__init__.py"
    if path == relative or not module_name(path):
        return {}
    tree = read_module(base, path)
    if tree is None:
        return {}
    bindings = {}
    for node in tree.body:
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            for name, target in imports(ast.Module(body=[node], type_ignores=[]), path).items():
                bindings[name] = (target, node.lineno)
        elif isinstance(node, ast.Assign):
            for lhs in node.targets:
                if not isinstance(lhs, ast.Name):
                    continue
                if isinstance(node.value, ast.Name) and node.value.id in bindings:
                    bindings[lhs.id] = (bindings[node.value.id][0], node.lineno)
                else:
                    bindings.pop(lhs.id, None)
    result = {}
    for name, (qualified, line) in bindings.items():
        module, _, symbol = qualified.rpartition(".")
        if module == module_name(relative) and not name.startswith("_"):
            result.setdefault(symbol, []).append({"name": f"{module_name(path)}.{name}",
                                                   "base_path": path.as_posix(), "line": line})
    return result


def route_evidence(sandbox, draft):
    """Report executed lines separately from code-object entry evidence."""
    result = body_reach(draft)
    if result["status"] != "miss":
        return result
    heads = [row for row in draft["observations"] if row["revision"] == "head"]
    coverage = heads[0]["test_body_changed_lines"]
    targets = []
    for path in sorted(coverage)[:MAX_FILES]:
        relative = Path(path)
        if (path not in sandbox.changed or relative.suffix != ".py" or corpus_for(relative)
                or relative.is_absolute() or any(part.startswith(".") for part in relative.parts)):
            continue
        tree = read_module(sandbox.case.head, path)
        if tree is None:
            continue
        bindings = _package_bindings(sandbox.case.base, relative)
        for owner, node in definitions(tree.body):
            if not any(node.lineno <= line <= node.end_lineno for line in coverage[path]["eligible"]):
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            entered = [start in head["test_body_entries"][path] for head in heads
                       if path in head.get("test_body_entries", {})]
            targets.append({"path": path, "symbol": f"{owner}.{node.name}" if owner else node.name,
                            "first_line": start, "entry_observed": entered if len(entered) == len(heads) else None})
            if aliases := bindings.get(owner or node.name):
                targets[-1]["base_package_bindings"] = aliases[:4]
            if len(targets) == MAX_ENTRIES:
                return {**result, "targets": targets}
    return {**result, "targets": targets}


def _retry_once(conversation, reviewer, prompt):
    llm = conversation.agent.llm
    limit, submit = llm._call_limit, llm._submit_only
    reviewer.limit = len(reviewer.attempts) + 1
    reviewer.deduplicate = True
    try:
        llm._submit_only = True
        llm._call_limit = min(limit, len(llm._dispatches) + 1)
        conversation.send_message(prompt)
        run_turn(conversation)
    finally:
        llm._submit_only, llm._call_limit = submit, limit


def improve_draft(conversation, reviewer, *, api_contracts=False, failure_repair=False,
                  iterative=False, prerequisites=False, setup_probe=False, progress=False, teardown=False, retain_trigger=False,
                  scoped_oracle=False, observable_repair=False, joint_repair=False,
                  adaptive_joint_repair=False, branch_repair=False):
    """Preserve the keyword interface used by standalone replay scripts."""
    policy = RepairPolicy(
        api_contracts=api_contracts, failure_repair=failure_repair, iterative=iterative,
        prerequisites=prerequisites, setup_probe=setup_probe, progress=progress, teardown=teardown,
        retain_trigger=retain_trigger, scoped_oracle=scoped_oracle, observable_repair=observable_repair,
        joint_repair=joint_repair, adaptive_joint_repair=adaptive_joint_repair, branch_repair=branch_repair,
    )
    return improve_with_policy(conversation, reviewer, policy)


def improve_with_policy(conversation, reviewer, policy: RepairPolicy | RuntimeRepair):
    llm = conversation.agent.llm
    start = len(llm._dispatches)
    attempts = reviewer.attempts
    anchor = attempts[0]
    source = (reviewer.output / anchor["artifact"]).read_bytes().decode()
    route = route_evidence(reviewer.sandbox, anchor)
    action = "keep"
    repair = None
    fixed = missing_unittest(source, anchor["observations"])
    case = reviewer.sandbox.case
    if fixed and not any((root / name).exists() for root in (case.base, case.head)
                         for name in ("unittest", "unittest.py")):
        action = "import_unittest"
        reviewer.limit = 2
        reviewer(SubmitTest(source=fixed, behavior=anchor["behavior"]))
        if screening_verdict(attempts[-1]) not in {"invalid_candidate", "infrastructure_failure", "inconsistent_replays"}:
            anchor = attempts[-1]
    if policy.iterative:
        from .repair_loop import run_repairs

        return run_repairs(conversation, reviewer, anchor, policy, mechanical=action == "import_unittest")
    if action == "keep" and route["status"] == "miss" and screening_verdict(anchor) == "passes_on_both":
        action = "budget_exhausted"
        if start < llm._call_limit:
            action = "retry_route"
            if policy.api_contracts:
                from ..context.api_contracts import api_contracts as collect

                if records := collect(case.base, case.instance.issue, route["targets"]):
                    route["base_api_contracts"] = records
            guidance = draft_route_guidance(contracts=bool(route.get("base_api_contracts")))
            _retry_once(conversation, reviewer, guidance + "\n" + json.dumps(route))
            if attempts[-1]["behavioral_candidate"]:
                anchor = attempts[-1]
    if policy.failure_repair and action in {"keep", "import_unittest"}:
        # The mechanical edit has no SDK action. Show the writer what actually ran.
        mechanical = action == "import_unittest"
        repair = repair_evidence(attempts[-1])
        if repair and start < llm._call_limit:
            action = "retry_after_import" if mechanical else "retry_failure"
            prompt = failure_repair_guidance(repair, mechanical=mechanical)
            _retry_once(conversation, reviewer, prompt)
            if attempts[-1]["behavioral_candidate"]:
                anchor = attempts[-1]
        elif repair and not mechanical:
            action = "budget_exhausted"
    ledger = {"action": action, "route": route, "anchor_sha256": anchor["sha256"],
              "draft_dispatches": start, "extra_dispatches": len(llm._dispatches) - start,
              "attempts": [row["sha256"] for row in attempts]}
    if repair:
        ledger["failure_repair"] = repair
    path = reviewer.output / "draft-quality.json"
    write_json(path, ledger)
    return anchor, sha(path.read_bytes())
