"""Propose and validate automatic panels after the candidate set is frozen."""

import ast
import difflib
import json
from pathlib import Path

from ..artifacts import write_json
from ..case import sha
from ..generation.access_context import read_module
from ..generation.review_probes import public_rivals
from .replay import feedback_edit_keys, measure, panel_file, replay_panel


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


def plan_for_frozen(sandbox, directory, witness, frozen, entries):
    edits = set()
    for entry in entries:
        edits.update(feedback_edit_keys(json.loads((frozen / entry['report']).read_bytes())))
    return build_panel(sandbox, directory, witness, training_edits=edits)


def comparison(manual, automatic):
    """Pair the exact frozen candidates and keep unknown outcomes out of agreement."""
    for key in ('instance', 'base_commit', 'production_patch_sha256', 'image_id'):
        if manual[key] != automatic[key]:
            raise ValueError(f'Panels differ in {key}')

    def rows(report):
        return {(row['candidate'], row['candidate_sha256']): row for row in report['candidates']}

    def evidence(report, row, role, positive, negative):
        variants = [variant for variant in report['variants'] if variant['role'] == role]
        outcomes = [row['variants'].get(variant['id'], {}).get('outcome')
                    if variant['status'] == 'calibrated' else None for variant in variants]
        if positive in outcomes:
            return True
        return False if outcomes and all(result == negative for result in outcomes) else None

    manual_rows, automatic_rows = rows(manual), rows(automatic)
    if manual_rows.keys() != automatic_rows.keys():
        raise ValueError('Panels must evaluate identical frozen candidate rows')
    result = {'instance': manual['instance'], 'manual_status': manual['status'],
              'automatic_status': automatic['status'], 'manual_panel_sha256': manual['panel_sha256'],
              'automatic_panel_sha256': automatic['panel_sha256'], 'candidate_comparisons': []}
    for key in manual_rows:
        row = {'candidate': key[0], 'candidate_sha256': key[1]}
        row['validation_profiles'] = {'manual': manual_rows[key].get('validation_profile'),
                                      'automatic': automatic_rows[key].get('validation_profile')}
        for label, role, positive, negative in (
            ('detects_partial', 'partial_fix', 'rejected', 'accepted'),
            ('rejects_control', 'accepted_control', 'rejected', 'accepted'),
        ):
            left = evidence(manual, manual_rows[key], role, positive, negative)
            right = evidence(automatic, automatic_rows[key], role, positive, negative)
            row[label] = {'manual': left, 'automatic': right,
                          'agrees': left == right if left is not None and right is not None else None}
        result['candidate_comparisons'].append(row)
    for label in ('detects_partial', 'rejects_control'):
        decisions = [row[label]['agrees'] for row in result['candidate_comparisons']]
        result[label] = {'agreements': decisions.count(True), 'disagreements': decisions.count(False),
                         'unmeasured': decisions.count(None)}
    return result


def validate_automatic_panel(args):
    def evaluate(sandbox, manual_path, frozen, entries, developer):
        manual = json.loads(manual_path.read_bytes())
        witness = panel_file(manual_path.parent, manual['witness'], manual['witness_sha256'])
        args.output.mkdir(parents=True, exist_ok=False)
        path, counts = plan_for_frozen(sandbox, args.output / 'automatic', witness, frozen, entries)
        sealed = measure(sandbox, manual_path, frozen, entries, developer)
        write_json(args.output / 'manual.json', sealed)
        if not all(counts.values()):
            write_json(args.output / 'comparison.json', {'instance': sealed['instance'],
                       'status': 'insufficient_proposals', 'proposals': counts, 'manual_status': sealed['status']})
            return 1
        generated = measure_automatic(sandbox, path, frozen, entries, developer, args.output)
        if sealed['status'] == 'reference_control_failed' or generated['status'] == 'reference_control_failed':
            write_json(args.output / 'comparison.json', {'instance': sealed['instance'],
                       'status': 'reference_control_failed', 'proposals': counts})
            return 1
        write_json(args.output / 'comparison.json', {**comparison(sealed, generated), 'proposals': counts})
        return 0 if sealed['status'] == generated['status'] == 'complete' else 1

    return replay_panel(args, evaluate)


def measure_automatic(sandbox, path, frozen, entries, developer, output):
    report = measure(sandbox, path, frozen, entries, developer)
    write_json(output / 'automatic.json', report)
    usable = [variant for variant in report['variants'] if variant['status'] == 'calibrated']
    if {variant['role'] for variant in usable} == {'partial_fix', 'accepted_control'}:
        plan = json.loads(path.read_bytes())
        ids = {variant['id'] for variant in usable}
        plan['variants'] = [variant for variant in plan['variants'] if variant['id'] in ids]
        plan['proposal_panel_sha256'] = report['panel_sha256']
        write_json(path.with_name('calibrated-panel.json'), plan)
    return report


def automatic_panel(args):
    witness = args.witness.read_bytes()

    def evaluate(sandbox, _, frozen, entries, developer):
        args.output.mkdir(parents=True, exist_ok=False)
        path, counts = plan_for_frozen(sandbox, args.output / 'automatic', witness, frozen, entries)
        if not all(counts.values()):
            write_json(args.output / 'automatic.json', {'instance': args.instance_id,
                       'status': 'insufficient_proposals', 'proposals': counts})
            return 1
        result = measure_automatic(sandbox, path, frozen, entries, developer, args.output)
        return 0 if result['status'] == 'complete' else 1

    return replay_panel(args, evaluate, instance_id=args.instance_id)
