"""Describe assertion syntax within a frozen test excerpt, without assigning a quality score."""
import ast
from collections import Counter
from textwrap import dedent
from unittest import TestCase


def _uses_value(node):
    """A source index needs a check on a value, not just a literal or message."""
    if isinstance(node, ast.Assert):
        operands = [node.test]
    else:
        one_operand = {"assertTrue", "assertFalse", "assertIsNone", "assertIsNotNone"}
        operands = node.args[:1 if node.func.attr in one_operand else 2]
    return any(isinstance(n, (ast.Name, ast.Call)) for expr in operands for n in ast.walk(expr))


def assertion_profile(source, *, require_operand=False):
    try:
        module = ast.parse(dedent(source))
    except (SyntaxError, ValueError):
        return {"status": "unparsed"}
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef)
    roots = [*module.body, *(child for node in module.body if isinstance(node, ast.ClassDef) for child in node.body)]
    matches = [node for node in roots if isinstance(node, definitions) and node.name.startswith("test")]
    if len(matches) != 1:
        return {"status": "ambiguous_test_scope"}
    test, = matches
    checks = []
    pending = list(test.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (*definitions, ast.ClassDef, ast.Lambda)):
            continue
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Assert):
            kind = "assert_comparison" if isinstance(node.test, ast.Compare) else "assert_condition"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            receiver = node.func.value.id
            method = node.func.attr
            if receiver == "self" and method.startswith("assert") and callable(getattr(TestCase, method, None)):
                kind = "self." + method
            elif receiver == "pytest" and method in {"raises", "warns"}:
                kind = "pytest." + method
            else:
                continue
        else:
            continue
        if require_operand and not _uses_value(node):
            continue
        checks.append({"line_in_excerpt": node.lineno, "form": kind})
    checks.sort(key=lambda row: (row["line_in_excerpt"], row["form"]))
    return {"status": "measured", "function_span_lines": test.end_lineno - test.lineno + 1,
            "recognized_sites": checks, "form_counts": dict(Counter(site["form"] for site in checks))}
