"""Generate small public counterexamples. Never infer expected values from a run."""

import ast
from collections import defaultdict
from itertools import zip_longest

from .assertion_repair import _assertion
from .review_probes import Rival


def executable_tree(source):
    """Ignore docstring contents when comparing two candidate repairs."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body.pop(0)
    return ast.dump(tree)


def value_edits(name, source, tree, changed):
    """Propose loss of meaningful whitespace, zero, or a slice endpoint."""
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if getattr(node, 'lineno', None) not in changed or node.lineno != node.end_lineno:
            continue
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str"
                and len(node.args) == 1 and not node.keywords):
            edits = [("strip significant whitespace", "{}.strip()"),
                     ("drop zero when rendering", "str({} or '')")]
            targets = [node, node.args[0]]
        elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
              and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
            edits = [("strip significant whitespace from a lookup", "{}.strip()")]
            targets = [node]
        elif isinstance(node, ast.Slice) and node.upper is not None:
            edits = [("omit final element", "({}) - 1")]
            targets = [node.upper]
        else:
            continue
        i = node.lineno - 1
        for (description, template), target in zip(edits, targets, strict=True):
            line = lines[i]
            old = line[target.col_offset:target.end_col_offset]
            replacement = template.format(old.decode()).encode()
            edited = line[:target.col_offset] + replacement + line[target.end_col_offset:]
            yield Rival(name, node.lineno, description, b"".join([*lines[:i], edited, *lines[i+1:]]))


def _literal_groups(method):
    """Pair data shared by setup and assertions, including decimal rendering."""
    groups = defaultdict(list)
    checks, inputs, excluded = set(), set(), set()
    for node in ast.walk(method):
        if _assertion(node):
            checks.update(ast.walk(node))
            if isinstance(node, ast.Expr):
                excluded.add(node.value)
        if isinstance(node, (ast.JoinedStr, ast.Subscript)):
            excluded.update(ast.walk(node))
    for node in ast.walk(method):
        if node in excluded:
            continue
        if isinstance(node, ast.Call):
            inputs.update(ast.walk(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            inputs.update(ast.walk(node.value))
        elif (isinstance(node, ast.Constant) and type(node.value) in (str, int)
              and node.lineno == node.end_lineno and 0 < len(str(node.value)) <= 64):
            groups[str(node.value)].append(node)
    # Prefer shared input/expected data, then diversify by transformation.
    families = defaultdict(list)
    for text, group in sorted(groups.items(), key=lambda item: (
            not checks.intersection(item[1]), len(item[1]) < 2)):
        if not inputs.intersection(group):
            continue
        if any(type(node.value) is int for node in group):
            families["number"].append((group, "0" if text != "0" else "1"))
        else:
            families["string"].append((group, " " + text + " "))
    for batch in zip_longest(*families.values()):
        yield from (proposal for proposal in batch if proposal is not None)


def siblings(source, limit=2):
    """Apply one consistent data substitution. Keep all calls and predicates intact."""
    tree = ast.parse(source)
    methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    if len(methods) != 1 or limit <= 0:
        return
    for group, value in _literal_groups(methods[0]):
        lines = source.splitlines(keepends=True)
        for node in sorted(group, key=lambda n: (n.lineno, n.col_offset), reverse=True):
            line = lines[node.lineno-1]
            data = repr(value).encode() if type(node.value) is str else value.encode()
            lines[node.lineno-1] = line[:node.col_offset] + data + line[node.end_col_offset:]
        changed = b"".join(lines)
        try:
            compile(changed, "<training>", "exec", dont_inherit=True)
        except (SyntaxError, ValueError, RecursionError):
            continue
        numeric = any(type(n.value) is int for n in group)
        yield changed, {"from": int(group[0].value) if numeric else group[0].value,
                        "to": int(value) if numeric else value, "lines": sorted({n.lineno for n in group})}
        limit -= 1
        if limit == 0:
            break
