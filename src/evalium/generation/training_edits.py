"""Generate small training challenges from changed production code only."""

import ast
from pathlib import Path

from .access_context import read_module
from .edit_bindings import EditChecks
from .edit_identity import tree_id
from .review_probes import Rival, public_rivals

MAX_EDITS = 3
# Only calls with literal arguments. A successful parse does not establish
# the type of the receiver, so these remain hypotheses, never evaluation data.
_LIMITABLE = {"replace": 2, "split": 1, "rsplit": 1}


def _limits(name, source, tree, changed):
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        method = node.func.attr
        if (node.lineno != node.end_lineno or node.lineno not in changed
                or node.keywords or len(node.args) != _LIMITABLE.get(method)
                or not all(isinstance(arg, ast.Constant) and isinstance(arg.value, (str, bytes))
                           for arg in node.args)):
            continue
        index = node.lineno - 1
        line = lines[index]
        offset = node.args[-1].end_col_offset
        if line[node.end_col_offset - 1:node.end_col_offset] != b")":
            continue
        modified = line[:offset] + b", 1" + line[offset:]
        yield Rival(name, node.lineno, f"limit {method} to one occurrence",
                    b"".join([*lines[:index], modified, *lines[index + 1:]]))


def _boundary_edits(name, source, tree, changed):
    lines = source.splitlines(keepends=True)
    swaps = {b">": b">=", b"<": b"<=", b">=": b">", b"<=": b"<"}
    for node in ast.walk(tree):
        if (not isinstance(node, ast.Compare) or len(node.ops) != 1
                or node.lineno != node.end_lineno or node.lineno not in changed):
            continue
        index = node.lineno - 1
        line = lines[index]
        start, end = node.left.end_col_offset, node.comparators[0].col_offset
        region = line[start:end]
        operator = region.strip()
        if operator in swaps:
            modified = line[:start] + region.replace(operator, swaps[operator]) + line[end:]
            yield Rival(name, node.lineno, "toggle comparison boundary",
                        b"".join([*lines[:index], modified, *lines[index + 1:]]))


def _local_edits(sandbox):
    base, head = sandbox.case.base.resolve(), sandbox.case.head.resolve()
    for name, changed in sorted(sandbox.changed.items()):
        path = Path(name)
        if path.is_absolute() or path.suffix != ".py" or ".." in path.parts:
            continue
        tree, original = read_module(head, path), read_module(base, path)
        if tree is None or original is None:
            continue
        source = (head / path).read_bytes()
        try:
            source.decode("utf-8")
        except UnicodeDecodeError:
            continue
        excluded = {ast.dump(tree), ast.dump(original)}
        for recipe in (_limits, _boundary_edits):
            for rival in recipe(name, source, tree, set(changed)):
                try:
                    compile(rival.content, name, "exec", dont_inherit=True)
                    if ast.dump(ast.parse(rival.content)) not in excluded:
                        yield rival
                except (ValueError, SyntaxError, RecursionError):
                    continue


def training_rivals(sandbox, *, exclusions=None):
    """Cap before execution, independent of the candidate, witness, and panel."""
    result, seen = {}, set()
    checks = EditChecks(sandbox)
    for proposals in (_local_edits(sandbox), public_rivals(sandbox, filter_equivalent=True).values()):
        for rival in proposals:
            identity = tree_id(rival.path, rival.content)
            if identity in seen:
                continue
            seen.add(identity)
            try:
                risks = list(checks.risks(rival.path, ast.parse(rival.content)))
            except (SyntaxError, ValueError, RecursionError):
                risks = [{"reason": "binding_analysis_unavailable"}]
            if risks:
                if exclusions is not None:
                    exclusions.append({**rival.describe(), "risks": risks})
                continue
            result[rival.describe()["id"]] = rival
            if len(result) == MAX_EDITS:
                return result
    return result
