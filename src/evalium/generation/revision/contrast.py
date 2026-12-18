"""Public decision boundaries for the optional OpenHands refinement arm."""
import ast
import operator
from pathlib import Path


def changed_predicates(root: Path, changed: dict[str, list[int]], limit=4):
    """Report changed conditions from the production tree in source order."""
    result = []
    for path, numbers in sorted(changed.items()):
        source = (root / path).resolve()
        if not source.is_relative_to(root.resolve()) or not source.is_file():
            continue
        try:
            module = ast.parse(source.read_bytes(), filename=path)
        except (SyntaxError, ValueError):
            continue
        conditions = []
        for node in ast.walk(module):
            if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
                conditions.append(node.test)
            elif isinstance(node, ast.comprehension):
                conditions.extend(node.ifs)
        seen = set()
        for expr in sorted(conditions, key=lambda e: (e.lineno, e.col_offset)):
            if not any(expr.lineno <= line <= expr.end_lineno for line in numbers):
                continue
            condition = ast.unparse(expr)
            key = (expr.lineno, condition)
            if key not in seen:
                result.append({"file": path, "line": expr.lineno, "condition": condition[:300]})
                seen.add(key)
            if len(result) == limit:
                return result
    return result



def disagreement_examples(predicates):
    """Concrete scalar inputs on which two simple guard expressions disagree.

    Derive the rival solely from public Python syntax. Values are examples in
    the expression's domain; the agent must justify applicability at the API.
    """
    proposals = []
    ordered = {ast.Lt: (operator.lt, operator.le, "<="), ast.LtE: (operator.le, operator.lt, "<"),
               ast.Gt: (operator.gt, operator.ge, ">="), ast.GtE: (operator.ge, operator.gt, ">")}
    for entry in predicates:
        try:
            expr = ast.parse(entry["condition"], mode="eval").body
        except SyntaxError:  # The display string of a long predicate may be truncated.
            continue
        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or not isinstance(expr.left, ast.Name):
            continue
        name, op, rhs = expr.left.id, type(expr.ops[0]), expr.comparators[0]
        if not isinstance(rhs, ast.Constant):
            continue
        if rhs.value is None and op in (ast.Is, ast.IsNot):
            if op is ast.IsNot:
                actual, rival, spelling = lambda v: v is not None, bool, f"bool({name})"
            else:
                actual, rival, spelling = lambda v: v is None, lambda v: not v, f"not {name}"
            values = [None, "", 0, False, "example", 1]
        elif type(rhs.value) in (float, int) and op in ordered:
            actual_op, rival_op, symbol = ordered[op]
            actual = lambda v: actual_op(v, rhs.value)
            rival = lambda v: rival_op(v, rhs.value)
            spelling = f"{name} {symbol} {rhs.value!r}"
            values = [rhs.value - 1, rhs.value, rhs.value + 1]
        else:
            continue
        disagreements = [{"value": v, "head_condition": actual(v), "rival_condition": rival(v)}
                         for v in values if actual(v) != rival(v)]
        if disagreements:
            proposals.append({**entry, "hypothetical_rival": spelling, "disagreements": disagreements})
    return proposals
