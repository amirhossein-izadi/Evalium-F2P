"""Conservative fallback for a fully exhausted, conclusive training panel."""

import ast
import json

from ...artifacts import sha
from .assertion_repair import _names, _split
from ..candidates.selection import head_coverage


def _literal_oracle(review):
    if (review.get("status") != "gap" or review.get("change") != "add_case"
            or not review.get("issue_quote") or review["issue_quote"] != review.get("evidence")):
        return None
    predicate = ast.parse(review["predicate"], mode="eval").body
    if not (isinstance(predicate, ast.Compare) and len(predicate.ops) == 1
            and isinstance(predicate.ops[0], ast.Eq) and isinstance(predicate.left, ast.Name)
            and predicate.left.id == "actual"):
        return None
    expected = predicate.comparators[0]
    if not isinstance(expected, ast.Constant):
        return None
    if isinstance(expected.value, str) and (
            review.get("oracle") != "specified_text" or expected.value not in review["issue_quote"]):
        return None
    return ast.dump(expected)


def _appended_check(original, revised, review):
    """Require an intact AST prefix and a check of a fresh computation, without eval."""
    expected = _literal_oracle(review)
    before, after = _split(original), _split(revised)
    if not expected or before[:2] != after[:2]:
        return False
    prefix = len(before[2])
    if list(map(ast.dump, before[2])) != list(map(ast.dump, after[2][:prefix])):
        return False
    bound = _names(ast.parse(original))
    added = after[2][prefix:]
    if not added:
        return False
    computed = set()
    for node in added[:-1]:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            return False
        target = node.targets[0]
        targets = target.elts if isinstance(target, ast.Tuple) else [target]
        if any(not isinstance(t, ast.Name) or t.id in bound for t in targets):
            return False
        if any(isinstance(n, (ast.NamedExpr, ast.Lambda, ast.comprehension)) for n in ast.walk(node.value)):
            return False
        bound.update(t.id for t in targets)
        if any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
            computed.update(t.id for t in targets)
    check = added[-1]
    if not isinstance(check, ast.Expr) or not isinstance(check.value, ast.Call):
        return False
    call = check.value
    if (ast.unparse(call.func) != "self.assertEqual" or len(call.args) != 2 or call.keywords
            or ast.dump(call.args[1]) != expected):
        return False
    actual = call.args[0]
    return (isinstance(actual, ast.Call) or bool(_names(actual) & computed)) and all(
        ast.dump(check) != ast.dump(n) for n in before[2])


def _strict_gain(old, new):
    for row in (old, new):
        heads = [ob for ob in row["observations"] if ob["revision"] == "head"]
        if len(heads) != 2 or any(ob.get("test_body_coverage_measured") is not True for ob in heads):
            return False
    gain = False
    for branches in (False, True):
        a, b = (head_coverage(row, branches=branches) for row in (old, new))
        if not a or not b or a[0] != b[0] or not a[1] <= b[1]:
            return False
        gain |= a[1] < b[1]
    return gain


def saturated_decision(decision, stage, incumbent, trial, screens, controls, review_sha):
    """Only a new coverage point can break a saturation tie. Never record it as a kill."""
    if decision["reason"] != "no_demonstrated_gain" or not controls:
        return decision
    expected = dict.fromkeys(controls, "rejected")
    if (incumbent["outcomes"] != expected or trial["outcomes"] != expected
            or any(check["status"] != "passed" for check in controls.values())):
        return decision
    old, new = (next(s for s in screens if s["artifact"] == r["artifact"]) for r in (incumbent, trial))
    if not _strict_gain(old, new):
        return decision
    raw = (stage / "behavior-review.json").read_bytes()
    if sha(raw) != review_sha:
        raise ValueError("Review changed after dispatch")
    original, revised = ((stage / r["artifact"]).read_bytes() for r in (incumbent, trial))
    if sha(original) != incumbent["sha256"] or sha(revised) != trial["sha256"]:
        raise ValueError("Hardening source changed")
    try:
        supported = _appended_check(original, revised, json.loads(raw))
    except (ValueError, KeyError, SyntaxError, RecursionError, TypeError):
        return decision
    if not supported:
        return decision
    return {**decision, "promoted": True, "reason": "saturated_additive_coverage"}
