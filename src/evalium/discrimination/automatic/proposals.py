"""Generate deterministic panel proposals from the public production patch."""

import ast
import difflib
from pathlib import Path

from ...artifacts import sha, write_json
from ...generation.context.access_context import read_module
from ...generation.rivals.edit_identity import tree_id
from ...generation.rivals.review_probes import public_rivals
from ...generation.rivals.edit_bindings import EditChecks


def replace_expression(content, expression, replacement):
    lines = content.splitlines(keepends=True)
    start = expression.lineno - 1
    end = expression.end_lineno - 1
    return b''.join([*lines[:start], lines[start][:expression.col_offset], replacement,
                     lines[end][expression.end_col_offset:], *lines[end + 1:]])


def _omissions(node, line):
    """A missing step in a chained transformation or a missing boolean alternative."""
    def part(expr):
        return line[expr.col_offset:expr.end_col_offset]

    if isinstance(node, ast.BoolOp) and len(node.values) == 2:
        for keep in node.values:
            yield b"(" + part(keep) + b")", "omit_boolean_operand"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        receiver = node.func.value
        if isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute):
            if receiver.func.attr == node.func.attr:
                yield part(receiver), "omit_last_chain_step"
                yield part(receiver.func.value) + line[receiver.end_col_offset:node.end_col_offset], "omit_inner_chain_step"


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
        try:
            before.decode("utf-8")
        except UnicodeDecodeError:
            continue
        changed = set(changed)
        original_ast = ast.dump(tree)
        lines = before.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, (ast.BoolOp, ast.Call)) and node.lineno == node.end_lineno and node.lineno in changed:
                for replacement, recipe in _omissions(node, lines[node.lineno - 1]):
                    yield name, before, replace_expression(before, node, replacement), "partial_fix", recipe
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
                # Truth is observed only at a condition. Never apply this to
                # a returned value, where converting to bool changes the API.
                control = replace_expression(before, expression, b"(not not (" + fragment + b"))")
                yield name, before, control, "accepted_control", "equivalent_truth_test"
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


def _witness_hits(observation):
    """One unscored head observation ranks proposals. Calibration always reruns."""
    if not observation or observation.get("status") != "passed":
        return {}
    if observation.get("test_body_coverage_measured") is not True:
        return {}
    return {path: sorted(set(row["hit"]) & set(row["eligible"]))
            for path, row in observation.get("test_body_changed_lines", {}).items() if row["hit"]}


def offset_omissions(sandbox, hits):
    """Omit an offset in a changed index. Avoid re-evaluating effectful operands."""
    for name, changed in sorted(sandbox.changed.items()):
        if not name.endswith(".py"):
            continue
        tree = read_module(sandbox.case.head, Path(name))
        if tree is None:
            continue
        before = (sandbox.case.head / name).read_bytes()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript) or not isinstance(node.ctx, ast.Load):
                continue
            index = node.slice
            if (not isinstance(index, ast.BinOp) or not isinstance(index.op, (ast.Add, ast.Sub))
                    or index.lineno not in changed or index.lineno != index.end_lineno
                    or hits and index.lineno not in hits.get(name, ())
                    or not isinstance(index.left, ast.Name) or not isinstance(index.right, (ast.Name, ast.Constant))):
                continue
            yield name, before, replace_expression(before, index, index.left.id.encode()), "partial_fix", "omit_index_offset"


def build_panel(sandbox, directory, witness, *, partial_limit=4, control_limit=2,
                training_edits=frozenset(), witness_observation=None, reserve_partials=0,
                witness_ranked=False):
    """Freeze deterministic recipes and checksums without looking at candidate or manual outcomes."""
    if type(reserve_partials) is not int or reserve_partials < 0:
        raise ValueError("reserve_partials must be a nonnegative integer")
    hits = _witness_hits(witness_observation)
    task = sandbox.case.instance
    directory.mkdir()
    (directory / 'witness.py').write_bytes(witness)
    panel = {'instance': task.instance_id, 'base_commit': task.base_commit,
             'patch_sha256': sha(sandbox.case.patch.encode()), 'witness': 'witness.py',
             'witness_sha256': sha(witness), 'generator': 'public-patch-recipes-v8',
             'ranking': 'witness_body_hits_first' if hits else 'patch_order',
             'witness_body_hits': hits,
             'excluded_training_edits': [], 'excluded_binding_risks': [], 'variants': []}
    counts = {'partial_fix': 0, 'accepted_control': 0}
    limits = {'partial_fix': partial_limit, 'accepted_control': control_limit}
    seen = set()
    partial_trees = set()
    originals = {}
    checks = EditChecks(sandbox)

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
            if recipe == "ast_equivalent_parentheses" and ast.dump(ast.parse(before)) != ast.dump(ast.parse(after)):
                return
            if (path, tree_id(path, after)) in training_edits:
                panel['excluded_training_edits'].append({'path': path, 'id': edit_key[1], 'recipe': recipe,
                                                         'reason': 'same_ast'})
                return
            if role == 'partial_fix':
                if path not in originals:
                    originals[path] = {sha(ast.dump(ast.parse(before)).encode())}
                    base = sandbox.case.base / path
                    if (base.resolve().is_relative_to(sandbox.case.base.resolve())
                            and base.is_file() and base.stat().st_size <= 128_000):
                        originals[path].add(sha(ast.dump(ast.parse(base.read_bytes())).encode()))
                proposed = ast.parse(after)
                tree_key = (path, sha(ast.dump(proposed).encode()))
                if tree_key[1] in originals[path] or tree_key in partial_trees:
                    return
                partial_trees.add(tree_key)
                if recipe == 'restore_patch_edit':
                    risks = list(checks.risks(path, proposed))
                    if risks:
                        panel['excluded_binding_risks'].append({'path': path, 'sha256': digest, 'risks': risks})
                        return
        except (ValueError, SyntaxError, RecursionError):
            return
        counts[role] += 1
        name = f'auto-{recipe}-{digest[:12]}'
        filename = name + '.patch'
        (directory / filename).write_bytes(patch)
        panel['variants'].append({'id': name, 'role': role, 'recipe': recipe, 'patch': filename, 'sha256': digest})

    rivals = list(public_rivals(sandbox, filter_equivalent=True).values())
    rivals.sort(key=lambda r: r.line not in hits.get(r.path, ()))
    if witness_ranked:
        from itertools import chain
        from .ranking import guard_recipes, ranked

        panel.update(generator="public-patch-recipes-v9", ranking="executed_span_then_family" if hits else "patch_order")
        restores = ((r.path, (sandbox.case.head / r.path).read_bytes(), r.content,
                     "partial_fix", "restore_patch_edit") for r in rivals)
        pool = chain(restores, guard_recipes(sandbox, hits, replace_expression),
                     offset_omissions(sandbox, hits), procedural_variants(sandbox))
        for recipe in ranked(pool, hits):
            add(*recipe)
            if counts == limits:
                break
    if not witness_ranked or counts != limits:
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
    if reserve_partials or witness_ranked:
        # Preserve the exact legacy prefix. Only calibration failures can open slots.
        primary = len(panel["variants"])
        panel["reserve_policy"] = {"primary_count": primary, "partial_target": partial_limit,
                                   "control_target": control_limit, "limit": reserve_partials}
    if reserve_partials:
        limits["partial_fix"] = counts["partial_fix"] + reserve_partials
        for recipe in offset_omissions(sandbox, hits):
            add(*recipe)
            if counts["partial_fix"] >= limits["partial_fix"]:
                break
        extras = public_rivals(sandbox, limit=32, filter_equivalent=True).values()
        for rival in sorted(extras, key=lambda r: r.line not in hits.get(r.path, ())):
            if counts["partial_fix"] >= limits["partial_fix"]:
                break
            before = (sandbox.case.head / rival.path).read_bytes()
            add(rival.path, before, rival.content, "partial_fix", "restore_patch_edit")
        for recipe in procedural_variants(sandbox):
            if counts["partial_fix"] >= limits["partial_fix"]:
                break
            if recipe[3] == "partial_fix":
                add(*recipe)
    path = directory / 'panel.json'
    write_json(path, panel)
    return path, counts
