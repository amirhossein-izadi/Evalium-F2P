"""Generate deterministic panel proposals from the public production patch."""

import ast
import difflib
from pathlib import Path

from ...artifacts import write_json
from ...case import sha
from ...generation.access_context import read_module
from ...generation.review_probes import public_rivals


def replace_expression(content, expression, replacement):
    lines = content.splitlines(keepends=True)
    start = expression.lineno - 1
    end = expression.end_lineno - 1
    return b''.join([*lines[:start], lines[start][:expression.col_offset], replacement,
                     lines[end][expression.end_col_offset:], *lines[end + 1:]])


def procedural_variants(sandbox):
    """Use guard mutations as partial-fix hypotheses and AST identity as a control."""
    head = sandbox.case.head.resolve()
    for name, changed in sorted(sandbox.changed.items()):
        path = Path(name)
        if path.suffix != '.py':
            continue
        tree = read_module(head, path)
        if tree is None:
            continue
        before = (head / name).read_bytes()
        changed = set(changed)
        original_ast = ast.dump(tree)
        lines = before.splitlines(keepends=True)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.If, ast.IfExp, ast.Return, ast.Assign, ast.AnnAssign, ast.Compare)):
                continue
            if isinstance(node, (ast.If, ast.IfExp)):
                expression = node.test
            elif isinstance(node, ast.Compare):
                expression = node
            else:
                expression = node.value
            if expression is None or expression.lineno not in changed or expression.lineno != expression.end_lineno:
                continue
            fragment = lines[expression.lineno - 1][expression.col_offset:expression.end_col_offset]
            if not fragment.strip():
                continue
            after = replace_expression(before, expression, b'(' + fragment + b')')
            try:
                equivalent = ast.dump(ast.parse(after)) == original_ast
            except (SyntaxError, ValueError):
                equivalent = False
            if equivalent:
                yield name, before, after, 'accepted_control', 'ast_equivalent_parentheses'
            if isinstance(node, (ast.If, ast.IfExp)):
                after = replace_expression(before, expression, b'False')
                yield name, before, after, 'partial_fix', 'disable_changed_guard'
            if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.IsNot)
                    and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None):
                operand = lines[node.lineno - 1][node.left.col_offset:node.left.end_col_offset]
                after = replace_expression(before, node, b'bool(' + operand + b')')
                yield name, before, after, 'partial_fix', 'confuse_none_with_falsey_value'


def delta(path, before, after):
    lines = difflib.diff_bytes(difflib.unified_diff, before.splitlines(keepends=True),
                               after.splitlines(keepends=True), ('a/' + path + '\t').encode(),
                               ('b/' + path + '\t').encode())
    return b''.join(line if line.endswith(b'\n') else line + b'\n\\ No newline at end of file\n' for line in lines)


def build_panel(sandbox, directory, witness, *, partial_limit=4, control_limit=2, training_edits=frozenset()):
    """Freeze deterministic recipes and checksums without looking at candidate or manual outcomes."""
    task = sandbox.case.instance
    directory.mkdir()
    (directory / 'witness.py').write_bytes(witness)
    panel = {'instance': task.instance_id, 'base_commit': task.base_commit,
             'patch_sha256': sha(sandbox.case.patch.encode()), 'witness': 'witness.py',
             'witness_sha256': sha(witness), 'generator': 'public-patch-recipes-v1',
             'excluded_training_edits': [], 'variants': []}
    counts = {'partial_fix': 0, 'accepted_control': 0}
    limits = {'partial_fix': partial_limit, 'accepted_control': control_limit}
    seen = set()

    def add(path, before, after, role, recipe):
        if counts[role] >= limits[role] or before == after or any(c in path for c in '\n\r\t'):
            return
        patch = delta(path, before, after)
        digest = sha(patch)
        if not patch or digest in seen:
            return
        seen.add(digest)
        edit_key = (path, sha(path.encode() + b'\0' + after))
        if edit_key in training_edits:
            panel['excluded_training_edits'].append({'path': edit_key[0], 'id': edit_key[1], 'recipe': recipe})
            return
        try:
            compile(after, path, 'exec', dont_inherit=True)
        except (ValueError, SyntaxError):
            return
        counts[role] += 1
        name = f'auto-{recipe}-{digest[:12]}'
        filename = name + '.patch'
        (directory / filename).write_bytes(patch)
        panel['variants'].append({'id': name, 'role': role, 'recipe': recipe, 'patch': filename, 'sha256': digest})

    rivals = list(public_rivals(sandbox).values())
    for rival in rivals:
        before = (sandbox.case.head / rival.path).read_bytes()
        add(rival.path, before, rival.content, 'partial_fix', 'restore_patch_edit')
        if counts['partial_fix'] >= max(1, partial_limit - 1):
            break
    for recipe in procedural_variants(sandbox):
        add(*recipe)
        if counts == limits:
            break
    for rival in rivals:
        if counts['partial_fix'] >= partial_limit:
            break
        before = (sandbox.case.head / rival.path).read_bytes()
        add(rival.path, before, rival.content, 'partial_fix', 'restore_patch_edit')
    path = directory / 'panel.json'
    write_json(path, panel)
    return path, counts
