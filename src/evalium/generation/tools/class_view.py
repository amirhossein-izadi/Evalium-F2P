"""Represent a Python class without spending context on unrelated method bodies."""

import ast
import tokenize
from copy import copy
from textwrap import indent

from ..access_context import FUNCTION, MAX_FILE_BYTES

MAX_CLASS_BYTES = 6000
CONSTRUCTORS = {"__init__", "__new__"}
CLASS_ATTRIBUTES = (ast.Assign, ast.AnnAssign)


def _declaration(node):
    abbreviated = copy(node)
    abbreviated.body = [ast.Expr(value=ast.Constant(value=Ellipsis))]
    return ast.unparse(abbreviated)


def _start(node):
    return min((item.lineno for item in getattr(node, "decorator_list", ())), default=node.lineno)


def _member(node, lines):
    if isinstance(node, FUNCTION) and node.name not in CONSTRUCTORS:
        return indent(_declaration(node), "    ")
    if isinstance(node, (*FUNCTION, *CLASS_ATTRIBUTES)):
        return "\n".join(lines[_start(node) - 1:node.end_lineno])
    return None


def class_view(path, node):
    """Return whole members and an explicit line pointer if some exceed the budget."""
    try:
        if path.resolve(strict=True) != path or path.stat().st_size > MAX_FILE_BYTES:
            return None
        with tokenize.open(path) as stream:
            lines = stream.read().splitlines()
    except (OSError, RuntimeError, SyntaxError, UnicodeError):
        return None

    # Keep class bases and decorators, even if a member is too large for the tool.
    header = _declaration(node).rsplit("\n", 1)[0]
    result = {"source_kind": "class_summary", "end_line": node.end_lineno}
    if len(header.encode()) + len("\n    ...") > MAX_CLASS_BYTES:
        return {**result, "source": "", "source_truncated": True, "next_start": _start(node)}
    remaining = MAX_CLASS_BYTES - len(header.encode()) - len("\n    ...")
    pieces = [header]
    first_omitted = None
    for member in node.body:
        chunk = _member(member, lines)
        if chunk is None:
            continue
        size = len(chunk.encode()) + 1
        if size > remaining:
            if first_omitted is None:
                first_omitted = _start(member)
            continue
        pieces.append(chunk)
        remaining -= size
    if first_omitted is not None or len(pieces) == 1:
        pieces.append("    ...")
    result.update(source="\n".join(pieces), source_truncated=first_omitted is not None)
    if first_omitted is not None:
        result["next_start"] = first_omitted
    return result
