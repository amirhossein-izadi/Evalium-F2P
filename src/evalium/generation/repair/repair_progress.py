"""Keep a runnable starting point across repairs, independently of F2P credit."""
import ast
import re

from ...artifacts import sha
from ...scoring.coverage import stable_coverage
from .failure_repair import repair_evidence


_ATTRIBUTE = re.compile(r"AttributeError: '[^'\n]{1,128}' object has no attribute '([a-zA-Z_]\w{0,119})'")


def _runnable(row):
    evidence = repair_evidence(row)
    return evidence is not None and evidence["kind"] == "passes_both"


def _body_hits(row, *, status="passed"):
    heads = [obs for obs in row["observations"] if obs["revision"] == "head"]
    if not all(obs.get("test_body_coverage_measured") is True for obs in heads):
        return None
    coverage = stable_coverage(heads, "test_body_changed_lines", status=status)
    if not coverage:
        return None
    return tuple({(path, line) for path, counts in coverage.items() for line in counts[key]}
                 for key in ("eligible", "hit"))


def _placeholder(row, stage):
    """Recognize only bare unittest scaffolding with no fixture or product action."""
    if stage is None or not _runnable(row):
        return False
    source = (stage / row["artifact"]).read_bytes()
    if sha(source) != row["sha256"]:
        raise ValueError("repair source digest mismatch")
    return trivial_submission(source.decode(errors="surrogateescape"))


def trivial_submission(source):
    """Reject only provably inert files. Unknown syntax goes to the verifier."""
    try:
        return _bare_test(ast.parse(source))
    except (SyntaxError, RecursionError, UnicodeError):
        return False


def _bare_test(tree):
    if len(tree.body) == 1:
        return ast.unparse(tree.body[0]) in {"pass", "...", "placeholder"}
    # Standard unittest entry points are not run during test discovery.
    if (len(tree.body) == 3 and isinstance(tree.body[-1], ast.If)
            and ast.unparse(tree.body[-1].test) == "__name__ == '__main__'"
            and not tree.body[-1].orelse):
        tree.body.pop()
    if len(tree.body) != 2:
        return False
    header, cls = tree.body
    if (ast.unparse(header) not in {"import unittest", "from unittest import TestCase"}
            or not isinstance(cls, ast.ClassDef) or cls.decorator_list or cls.keywords
            or len(cls.bases) != 1 or ast.unparse(cls.bases[0]) not in {"unittest.TestCase", "TestCase"}
            or len(cls.body) != 1):
        return False
    method = cls.body[0]
    if (not isinstance(method, ast.FunctionDef) or method.decorator_list
            or not method.name.startswith("test") or ast.unparse(method.args) != "self"
            or method.returns or len(method.body) != 1):
        return False
    stmt = method.body[0]
    if ast.unparse(stmt) in {"pass", "assert True", "self.assertTrue(True)", "self.assertFalse(False)"}:
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if (ast.unparse(call.func) in {"self.assertEqual", "self.assertIs"} and not call.keywords
                and len(call.args) == 2 and all(isinstance(arg, ast.Constant) for arg in call.args)):
            return ast.dump(call.args[0]) == ast.dump(call.args[1])
    return False


def checkpoint(anchor, candidate, *, stage=None):
    """Prefer stable execution, then strict additional reach with no lost line.

    A real behavioral flip always wins. Never replace a head pass with an
    unattributed base error, nor discard a stable flip on scoring uncertainty.
    """
    if candidate["behavioral_candidate"]:
        return candidate
    if anchor["behavioral_candidate"] or anchor.get("stable_flip") or _placeholder(candidate, stage):
        return anchor
    if _placeholder(anchor, stage):
        # A repeatable assertion gives the next writer something concrete to fix.
        evidence = repair_evidence(candidate)
        return candidate if evidence and evidence["kind"] in {"passes_both", "assertion"} else anchor
    if not _runnable(candidate):
        return anchor
    if not _runnable(anchor):
        return candidate
    old, new = _body_hits(anchor), _body_hits(candidate)
    if old and new and old[0] == new[0] and old[1] < new[1]:
        return candidate
    return anchor


def _new_reach(anchor, latest):
    """Keep a promising trigger as a repair input only, never as the selected test."""
    evidence = repair_evidence(latest)
    if not evidence or evidence["kind"] not in {"call_contract", "assertion", "assertion_types"}:
        return None
    if evidence.get("revision") != "head" or not evidence.get("test_line"):
        return None
    before, after = _body_hits(anchor), _body_hits(latest, status=evidence["status"])
    if not before or not after or before[0] != after[0] or not before[1] < after[1] <= after[0]:
        return None
    return {"source": latest["sha256"], "prior_lines": len(before[1]), "current_lines": len(after[1]),
            "eligible_lines": len(after[0])}


def progress_note(attempts, anchor, *, stage=None, retain_trigger=False, fixed_joint=False):
    """Record blockers without forwarding observed values or exception text."""
    latest = attempts[-1]
    recent = []
    for row in attempts:
        evidence = repair_evidence(row, fixed_joint=fixed_joint)
        if evidence:
            recent.append(evidence["kind"])
    note = {"recent_outcomes": recent[-4:], "earlier_outcomes": max(0, len(recent) - 4)}
    if _placeholder(latest, stage):
        note["empty_test"] = latest["sha256"]
    if _runnable(anchor) and not _placeholder(anchor, stage):
        note["runnable"] = anchor["sha256"]
        note["restore"] = latest["sha256"] != anchor["sha256"]
        if evidence and evidence["kind"] == "variable_assertion":
            # Repair the latest assertion in place. The safe checkpoint remains selected.
            note["restore"] = False
        if retain_trigger and note["restore"] and (gain := _new_reach(anchor, latest)):
            note.update(restore=False, retain_trigger=gain)
    if stage is not None and evidence and not note.get("restore"):
        if site := _repair_site(stage, latest, evidence):
            note["repair_site"] = site
    if len(recent) > 1 and recent[-1] in recent[:-1] and recent[-1] != "passes_both":
        note["recurring_category"] = recent[-1]
    return note


def blocked_access(row, source):
    """Name an attribute already in the writer's code, never an observed value."""
    if sha(source) != row["sha256"]:
        raise ValueError("repair source digest mismatch")
    observations = row["observations"]
    if sorted(ob["revision"] for ob in observations) != ["base", "base", "head", "head"]:
        return None
    matches = set()
    for ob in observations:
        if ob["status"] != "error" or ob.get("exception") != "AttributeError":
            return None
        line = ob.get("test_line")
        tail = (ob.get("detail") or "").strip().split("\n")[-1]
        match = _ATTRIBUTE.fullmatch(tail)
        if not match or type(line) is not int:
            return None
        matches.add((line, match[1]))
    if len(matches) != 1:
        return None
    line, name = matches.pop()
    try:
        tree = ast.parse(source.decode())
    except (SyntaxError, RecursionError):
        return None
    accesses = {node.value.id for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name) and node.attr == name
                and node.lineno <= line <= node.end_lineno}
    if len(accesses) != 1:
        return None
    cleanup = any(isinstance(node, ast.Try) and any(
        stmt.lineno <= line <= stmt.end_lineno for stmt in node.finalbody
    ) for node in ast.walk(tree))
    return {"line": line, "access": f"{accesses.pop()}.{name}", "in_finally": cleanup}


def _repair_site(stage, row, evidence):
    """Localize a shared blocker without inferring an oracle from either revision."""
    kind = evidence["kind"]
    line = evidence.get("test_line")
    if (kind not in {"assertion", "assertion_types", "import", "call_contract"} or type(line) is not int or line < 1
            or evidence.get("revision") != "head"):
        return None
    observations = row["observations"]
    if kind == "assertion":
        # The buggy version may fail earlier, before reaching this assertion.
        observations = [o for o in observations if o["revision"] == "head"]
    if any(o.get("test_line") != line or not o.get("in_test_body")
           or o.get("status") != evidence["status"] for o in observations):
        return None
    if kind == "assertion_types":
        types = set(evidence["operand_types"])
        if (not types & {"builtins.str", "builtins.bytes"}
                or not types & {"builtins.list", "builtins.tuple", "builtins.set", "builtins.dict"}
                or any(o.get("assertion_operands") != observations[0].get("assertion_operands")
                       for o in observations)):
            return None
    elif kind == "import":
        missing = evidence.get("missing")
        if not missing or any(o.get("exception") != "ModuleNotFoundError" or
                              (o.get("detail") or "").rstrip().rpartition("\n")[2] !=
                              f"ModuleNotFoundError: No module named '{missing}'" for o in observations):
            return None
    source = (stage / row["artifact"]).read_bytes()
    if sha(source) != row["sha256"]:
        raise ValueError("repair source digest mismatch")
    try:
        tree = ast.parse(source.decode())
    except (SyntaxError, ValueError, RecursionError):
        return None
    if kind == "assertion":
        return _structural_check(tree, line)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.lineno <= line <= n.end_lineno]
    if kind == "call_contract":
        from ..context.path_contract import path_coercion

        return path_coercion(calls, observations)
    if kind == "assertion_types":
        matches = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "assertEqual"
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"]
        if len(matches) == 1:
            return {"kind": "representation_boundary", "line": line}
    else:
        matches = [n for n in calls if any(isinstance(arg, ast.Constant) and arg.value == missing
                                            for arg in [*n.args, *(kw.value for kw in n.keywords)])]
        if len(matches) == 1:
            return {"kind": "module_argument", "line": matches[0].lineno}
    return None


def _structural_check(tree, line):
    """Flag a possible reliance on representation, never a reason to drop a check."""
    from .observable_repair import _checks

    checks = [args for cls in tree.body if isinstance(cls, ast.ClassDef)
              for method in cls.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
              and method.name.startswith("test") and method.lineno <= line <= method.end_lineno
              for _, args in _checks(method, line)]
    if len(checks) != 1:
        return None
    for arg in checks[0]:
        for node in ast.walk(arg):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id in {"vars", "repr"} and len(node.args) == 1:
                return {"kind": "structural_check", "line": line}
            if node.func.id in {"isinstance", "type"} and node.args:
                if isinstance(node.args[0], (ast.Subscript, ast.Attribute)):
                    return {"kind": "structural_check", "line": line}
            if node.func.id in {"any", "all"} and len(node.args) == 1:
                gen = node.args[0]
                if (isinstance(gen, (ast.GeneratorExp, ast.ListComp))
                        and isinstance(gen.elt, ast.Call) and isinstance(gen.elt.func, ast.Name)
                        and gen.elt.func.id == "isinstance"):
                    return {"kind": "structural_check", "line": line}
    return None
