"""Generate small training challenges from changed production code only."""

import ast
from itertools import zip_longest
from pathlib import Path

from ..context.access_context import read_module
from .edit_bindings import EditChecks
from .edit_identity import tree_id
from .guard_edits import guard_edits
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


def _local_edits(sandbox, recipes=(_limits, _boundary_edits), *, targeted=False):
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
        if targeted:
            from .gap_edits import substantive_lines

            changed = substantive_lines((base / path).read_bytes(), source, changed)
        excluded = {ast.dump(tree), ast.dump(original)}
        for recipe in recipes:
            for rival in recipe(name, source, tree, set(changed)):
                try:
                    compile(rival.content, name, "exec", dont_inherit=True)
                    if ast.dump(ast.parse(rival.content)) not in excluded:
                        yield rival
                except (ValueError, SyntaxError, RecursionError):
                    continue


def training_rivals(sandbox, *, exclusions=None, diverse=False, targeted=False, behavioral=False):
    """Cap before execution, independent of the candidate, witness, and panel."""
    if behavioral and not targeted:
        raise ValueError("Behavioral screening requires targeted edits")
    result, seen = {}, set()
    originals = {}
    checks = EditChecks(sandbox)
    undos = public_rivals(sandbox, filter_equivalent=True).values()
    if targeted:
        from .gap_edits import partition_edits, structural_only

        streams = [_local_edits(sandbox, (f,), targeted=True) for f in (_boundary_edits, partition_edits, _limits)]
        if behavioral:
            from .rival_inputs import executable_tree, value_edits

            streams.insert(0, _local_edits(sandbox, (value_edits,), targeted=True))
        batches = zip_longest(*streams, undos)
    elif diverse:
        # Round-robin across mechanisms before consuming the common execution cap.
        streams = [_local_edits(sandbox, (f,)) for f in (_limits, _boundary_edits, guard_edits)]
        batches = zip_longest(*streams, undos)
    else:
        batches = (_local_edits(sandbox), undos)
    for proposals in batches:
        for rival in proposals:
            if rival is None:
                continue
            if targeted and structural_only((sandbox.case.head / rival.path).read_bytes(), rival):
                if exclusions is not None:
                    exclusions.append({**rival.describe(), "risks": [{"reason": "branch_relink_only"}]})
                continue
            if behavioral:
                if rival.path not in originals:
                    originals[rival.path] = {executable_tree((root / rival.path).read_bytes())
                                             for root in (sandbox.case.head, sandbox.case.base)}
                if executable_tree(rival.content) in originals[rival.path]:
                    if exclusions is not None:
                        exclusions.append({**rival.describe(), "risks": [{"reason": "no_executable_edit"}]})
                    continue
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
