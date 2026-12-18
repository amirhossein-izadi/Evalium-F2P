"""Calibrate proposals and replay frozen tests through the panel commands."""

import json

from ...artifacts import write_json
from ..independence import feedback_edit_keys
from ..replay import measure, panel_file, replay_panel
from .agreement import comparison
from .proposals import build_panel


def plan_for_frozen(sandbox, directory, witness, frozen, entries, *, reserve_partials=0,
                    witness_ranked=False, confirmation=None):
    edits = set()
    for entry in entries:
        report = json.loads((frozen / entry['report']).read_bytes())
        edits.update(feedback_edit_keys(report, sandbox))
    observation = sandbox.observe("head", witness)
    path, counts = build_panel(sandbox, directory, witness, training_edits=edits, witness_observation=observation,
                               reserve_partials=reserve_partials, witness_ranked=witness_ranked)
    if confirmation is not None:
        from ...artifacts import sha

        plan = json.loads(path.read_bytes())
        (directory / 'confirmation.py').write_bytes(confirmation)
        plan.update(confirmation="confirmation.py", confirmation_sha256=sha(confirmation))
        write_json(path, plan)
    return path, counts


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
        plan.pop("reserve_policy", None)
        plan['variants'] = [variant for variant in plan['variants'] if variant['id'] in ids]
        plan['proposal_panel_sha256'] = report['panel_sha256']
        write_json(path.with_name('calibrated-panel.json'), plan)
    return report


def automatic_panel(args):
    witness = args.witness.read_bytes()

    def evaluate(sandbox, _, frozen, entries, developer):
        args.output.mkdir(parents=True, exist_ok=False)
        path, counts = plan_for_frozen(sandbox, args.output / 'automatic', witness, frozen, entries,
                                       reserve_partials=getattr(args, "reserve_partials", 0),
                                       witness_ranked=getattr(args, "witness_ranked", False),
                                       confirmation=args.confirmation.read_bytes() if getattr(args, "confirmation", None) else None)
        if not all(counts.values()):
            write_json(args.output / 'automatic.json', {'instance': args.instance_id,
                       'status': 'insufficient_proposals', 'proposals': counts})
            return 1
        result = measure_automatic(sandbox, path, frozen, entries, developer, args.output)
        return 0 if result['status'] == 'complete' else 1

    return replay_panel(args, evaluate, instance_id=args.instance_id)
