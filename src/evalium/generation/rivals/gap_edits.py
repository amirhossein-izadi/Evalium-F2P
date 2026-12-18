"""Local counterfactuals that distinguish one input class at a time."""

import ast

from .guard_edits import _type_guards
from .review_probes import Rival


def _options(node):
    if isinstance(node, ast.Call):
        yield from _type_guards(node)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        right = node.comparators[0]
        if (isinstance(node.ops[0], ast.IsNot) and isinstance(right, ast.Constant)
                and right.value is None and isinstance(node.left, ast.Name)):
            yield node.left.id, "conflate absent and falsy values"
        if (isinstance(node.ops[0], ast.In) and isinstance(right, (ast.Tuple, ast.List))
                and len(right.elts) >= 2 and all(isinstance(e, ast.Constant) for e in right.elts)):
            for i, value in enumerate(right.elts):
                remaining = right.elts[:i] + right.elts[i+1:]
                if any(ast.dump(e) == ast.dump(value) for e in remaining):
                    continue
                yield (f"({ast.unparse(node.left)} in {ast.unparse(ast.Tuple(elts=remaining, ctx=ast.Load()))})",
                       "omit one accepted value")
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "abs" and not node.keywords and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)):
        yield node.args[0].id, "ignore magnitude for negative inputs"
    if isinstance(node, ast.BoolOp):
        # Drop a suffix only. Dropping a leading guard could dereference None.
        yield f"({ast.unparse(node.values[0])})", "ignore a later condition"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        if isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name):
            yield node.left.id, "omit modular reduction"


def partition_edits(name, source, tree, changed):
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if (getattr(node, "lineno", None) not in changed or node.lineno != node.end_lineno
                or not isinstance(node, (ast.Compare, ast.BoolOp, ast.Call, ast.BinOp))):
            continue
        if any(isinstance(n, (ast.NamedExpr, ast.Await, ast.Yield)) for n in ast.walk(node)):
            continue
        i = node.lineno - 1
        for replacement, change in _options(node):
            line = lines[i][:node.col_offset] + replacement.encode() + lines[i][node.end_col_offset:]
            yield Rival(name, node.lineno, change, b"".join([*lines[:i], line, *lines[i+1:]]))


def structural_only(original, rival):
    """Ignore branch re-linking alone. Do not claim general semantic equivalence."""
    pairs = [(a.strip(), b.strip()) for a, b in zip(original.splitlines(), rival.content.splitlines())
             if a != b]
    return (original.count(b"\n") == rival.content.count(b"\n") and bool(pairs)
            and all((a.startswith(b"elif ") and a[2:] == b)
                    or (b.startswith(b"elif ") and b[2:] == a) for a, b in pairs))


def substantive_lines(before, after, changed):
    """Drop aligned one-line formatting changes without erasing changes inside literals."""
    import io
    import tokenize
    from difflib import SequenceMatcher

    def tokens(line):
        try:
            # An isolated statement can also lose redundant parentheses.
            indent = line[:len(line)-len(line.lstrip())]
            return indent, ast.dump(ast.parse(line.lstrip()))
        except (SyntaxError, ValueError, RecursionError):
            pass
        try:
            return [(t.type, t.string) for t in tokenize.tokenize(io.BytesIO(line).readline)
                    if t.type not in (tokenize.COMMENT, tokenize.NEWLINE, tokenize.NL)]
        except (tokenize.TokenError, IndentationError, UnicodeError, SyntaxError):
            return None

    old, new = before.splitlines(), after.splitlines()
    result = set(changed)
    for kind, i, j, a, b in SequenceMatcher(None, old, new).get_opcodes():
        if kind != "replace" or b-a != j-i:
            continue
        for n in range(a, b):
            if n+1 in result:
                previous = tokens(old[i+n-a])
                if previous and previous == tokens(new[n]):
                    result.remove(n+1)
    return result
