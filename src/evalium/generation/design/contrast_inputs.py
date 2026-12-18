"""Select a public input contrast from changed Python expressions, never an oracle."""

import ast
from textwrap import dedent

from ...execution.sandbox import added_lines
from .output_routes import _fragments, output_route


def _axis(node):
    if isinstance(node, ast.IfExp):
        return "alternatives"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in {"hasattr", "getattr"}:
            return "override"
        if node.func.id in {"isinstance", "issubclass"}:
            return "category"
    if isinstance(node, ast.Compare):
        if any(isinstance(x, ast.Constant) and x.value is None for x in (node.left, *node.comparators)):
            return "missing"
        if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            return "membership"
        if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
            return "boundary"
        return "match"
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return "fallback"
    return None


def _roots(lines):
    try:
        yield ast.parse(dedent("\n".join(lines))), 0
        return
    except SyntaxError:
        pass
    except (ValueError, RecursionError, OverflowError):
        return
    # A unified hunk can start or end inside an unrelated block. Recover
    # standalone guards and expressions, without executing any repository code.
    for i, line in enumerate(lines):
        text = line.lstrip()
        if not text.startswith(("if ", "elif ", "return ", "if(", "elif(")) and " = " not in text:
            continue
        for end in range(i + 1, min(i + 16, len(lines)) + 1):
            statement = "\n".join(lines[i:end]).strip()
            if statement.startswith("elif"):
                statement = statement[2:]
            if statement.endswith(":"):
                statement += " pass"
            try:
                tree = ast.parse(statement)
            except SyntaxError:
                continue
            except (ValueError, RecursionError, OverflowError):
                break
            yield tree, i
            break


def contrast_route(patch):
    """Keep one actionable guard per file so an unrelated hunk cannot displace the plan."""
    decision = output_route(patch)
    choices = {}
    try:
        changes = added_lines(patch)
    except ValueError:
        return dict(decision, contrasts=choices)
    for path, start, lines in _fragments(patch, changes):
        targets = set(changes[path])
        for root, offset in _roots(lines):
            for node in ast.walk(root):
                kind = _axis(node)
                if not kind:
                    continue
                line = start + offset + node.lineno - 1
                if line not in targets:
                    continue
                old = choices.get(path)
                if old is None or (old["axis"] in {"match", "fallback"} and kind not in {"match", "fallback"}):
                    choices[path] = {"line": line, "axis": kind}
    return dict(decision, enabled=bool(choices or decision["focus"]), contrasts=choices)
