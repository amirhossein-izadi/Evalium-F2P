"""Rank public edits by executed locations, without reading candidate outcomes."""
import ast
from itertools import islice
from pathlib import Path

from ...generation.context.access_context import read_module


def touches_hit(before, after, hits):
    """Map the entire changed source span, including multiline statements."""
    lines = before.splitlines(keepends=True)
    edited = after.splitlines(keepends=True)
    start = 0
    while start < min(len(lines), len(edited)) and lines[start] == edited[start]:
        start += 1
    suffix = 0
    for original, replacement in zip(reversed(lines[start:]), reversed(edited[start:])):
        if original != replacement:
            break
        suffix += 1
    return any(start < line <= len(lines) - suffix for line in hits)


def guard_recipes(sandbox, hits, replace_expression):
    """Only mutate changed guards observed in the independent witness."""
    for name, changed in sorted(sandbox.changed.items()):
        if not name.endswith(".py") or not hits.get(name):
            continue
        root = sandbox.case.head
        tree = read_module(root, Path(name))
        if tree is None:
            continue
        before = (root / name).read_bytes()
        try:
            source = before.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.If, ast.IfExp)):
                continue
            test = node.test
            if (node.lineno not in hits[name] or node.lineno not in changed
                    or any(isinstance(n, (ast.NamedExpr, ast.Await, ast.Yield)) for n in ast.walk(test))):
                continue
            if isinstance(test, ast.BoolOp):
                for atom in test.values:
                    if atom.lineno not in changed or not isinstance(atom, ast.Compare):
                        continue
                    # Omit only this comparison, preserving evaluation order of the rest.
                    replacement = b"True" if isinstance(test.op, ast.And) else b"False"
                    yield name, before, replace_expression(before, atom, replacement), "partial_fix", "omit_guard_comparison"
            if test.lineno != test.end_lineno:
                original = ast.get_source_segment(source, test)
                for replacement, role, kind in (
                        (b"False", "partial_fix", "disable_changed_guard"),
                        (b"(" + original.encode() + b")", "accepted_control", "ast_equivalent_parentheses"),
                        (b"(not not (" + original.encode() + b"))", "accepted_control", "equivalent_truth_test")):
                    yield name, before, replace_expression(before, test, replacement), role, kind


def ranked(recipes, hits):
    """Prefer executed locations, then diversify by edit family within a tier."""
    if not hits:
        yield from recipes
        return
    # Materialize only a bounded prefix of diffs, not a repository-wide Cartesian product.
    rows = []
    seen = set()
    for item in islice(recipes, 64):
        name, before, after, role, kind = item
        missed = not touches_hit(before, after, hits.get(name, ()))
        key = (missed, role, kind)
        rows.append(((missed, key in seen), item))
        seen.add(key)
    for _, item in sorted(rows, key=lambda row: row[0]):
        yield item
