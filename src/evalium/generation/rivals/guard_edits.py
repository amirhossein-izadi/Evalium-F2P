"""Small, deterministic alternatives to reverting an entire patch."""

import ast

from .review_probes import Rival


def _type_guards(test):
    if not (isinstance(test, ast.Call) and isinstance(test.func, ast.Name)
            and test.func.id == "isinstance" and len(test.args) == 2 and not test.keywords):
        return
    value, types = test.args
    if not isinstance(value, ast.Name) or not isinstance(types, ast.Tuple) or len(types.elts) < 2:
        return
    if not all(isinstance(t, ast.Name) for t in types.elts):
        return
    for i in range(len(types.elts)):
        retained = types.elts[:i] + types.elts[i+1:]
        arg = retained[0] if len(retained) == 1 else ast.Tuple(elts=retained, ctx=ast.Load())
        yield f"isinstance({value.id}, {ast.unparse(arg)})", "omit one accepted type"
    if all(t.id in {"bytes", "bytearray", "str", "memoryview", "list", "tuple", "dict", "set"}
           for t in types.elts):
        yield f"({ast.unparse(test)} and {value.id})", "exclude empty inputs"


def guard_edits(name, source, tree, changed):
    """Change only a single-line guard, preserving surrounding bytes and line numbers."""
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.If, ast.IfExp)):
            continue
        test = node.test
        if (test.lineno not in changed or test.lineno != test.end_lineno
                or any(isinstance(n, (ast.NamedExpr, ast.Await, ast.Yield)) for n in ast.walk(test))):
            continue
        options = list(_type_guards(test))
        if not options and isinstance(test, (ast.Compare, ast.BoolOp, ast.Name)):
            options.append(("False", "skip the changed branch"))
            if node.orelse and isinstance(test, (ast.Compare, ast.Name)):
                options.append(("True", "apply the changed branch unconditionally"))
        index = test.lineno - 1
        line = lines[index]
        for replacement, description in options:
            edited = line[:test.col_offset] + replacement.encode() + line[test.end_col_offset:]
            yield Rival(name, test.lineno, description, b"".join([*lines[:index], edited, *lines[index+1:]]))
