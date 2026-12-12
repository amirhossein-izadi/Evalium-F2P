import json
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

from evalium.case import sha
from evalium.discrimination.automatic import build_panel, comparison
from evalium.generation.access_context import executed_access
from evalium.generation.hardening import Hardening, promotion
from evalium.worker.trace_access import collect


def test_dynamic_context_records_the_real_cross_file_route(tmp_path):
    code = {}
    exec(compile('def focal(value):\n    return value\n', str(tmp_path / 'changed.py'), 'exec'), code)
    exec(compile('def connect():\n    return focal("runtime-only value")\n', str(tmp_path / 'api.py'), 'exec'), code)

    def panel(_, *, inline):
        assert inline
        code['connect']()
        return {'status': 'passed'}

    trace = collect(panel, {}, [{'path': 'changed.py', 'first_line': 1, 'symbol': 'focal'}], [tmp_path])
    assert trace == {'status': 'found', 'routes': [[
        {'path': 'api.py', 'line': 1, 'symbol': 'connect'},
        {'path': 'changed.py', 'line': 1, 'symbol': 'focal'},
    ]]}


def test_dynamic_context_for_a_new_method_labels_enclosing_class_evidence(tmp_path):
    base, head = tmp_path / 'base', tmp_path / 'head'
    base.mkdir()
    head.mkdir()
    source = 'class Owner:\n    def existing(self):\n        return self\n'
    (base / 'api.py').write_text(source)
    (head / 'api.py').write_text(source + '    def new(self):\n        return self\n')

    def trace(focus):
        assert focus == [{'path': 'api.py', 'first_line': 2, 'symbol': 'Owner.existing'}]
        return {'status': 'no_observed_path', 'routes': []}

    sandbox = SimpleNamespace(case=SimpleNamespace(base=base, head=head), changed={'api.py': [4, 5]},
                              native_panel=None, trace_access=trace)
    result = executed_access(sandbox, {'entries': []})
    assert result['focus_scope'] == 'enclosing_base_class'
    assert result['routes'] == []


def test_hardening_retains_the_incumbent_on_a_loss_and_uses_the_remaining_budget(tmp_path):
    writer = SimpleNamespace(_dispatches=[], _call_limit=2)
    branch = SimpleNamespace(agent=SimpleNamespace(llm=writer), send_message=lambda _: None)
    reviewer = SimpleNamespace(attempts=[{'artifact': 'candidate-1.py'}])
    observations = [{'artifact': f'candidate-{i}.py', 'sha256': str(i), 'reference_eligible': True,
                     'outcomes': {'original': old, 'additional': new}}
                    for i, (old, new) in enumerate([('rejected', 'accepted'), ('inconclusive', 'rejected'),
                                                     ('rejected', 'rejected')], start=1)]
    for row in observations:
        (tmp_path / row['artifact']).write_text('test source')

    def submit(_):
        writer._dispatches.append({})
        reviewer.attempts.append({})
        return True

    rival = SimpleNamespace(path='example.py', content=b'x = 1', describe=lambda: {'id': 'rival'})
    with patch('evalium.generation.hardening.public_rivals', return_value=dict.fromkeys(observations[0]['outcomes'], rival)), \
         patch('evalium.generation.hardening.run_turn', side_effect=submit):
        hardening = Hardening(None, tmp_path)
        with patch.object(hardening, 'measure', side_effect=observations):
            hardening.run(branch, reviewer, '')
    log = json.loads((tmp_path / 'hardening.json').read_bytes())
    assert log['attempts'][1]['promotion']['reason'] == 'lost_detection'
    assert log['attempts'][2]['promotion']['reason'] == 'new_detection_without_loss'
    assert log['selected'] == 'candidate-3.py'
    assert len(writer._dispatches) == 2
    assert promotion(observations[0], {**observations[2], 'reference_eligible': False})['reason'] == 'reference_ineligible'


def test_auto_panel_freezes_applicable_edits_and_keeps_absence_of_evidence_unknown(tmp_path):
    base, head = tmp_path / 'base', tmp_path / 'head'
    base.mkdir()
    head.mkdir()
    (base / 'focal.py').write_text('def usable(values):\n    return list(values)\n')
    (head / 'focal.py').write_text('def usable(values):\n    return [item for item in values if item is not None]\n')
    task = SimpleNamespace(instance_id='example', base_commit='base')
    sandbox = SimpleNamespace(case=SimpleNamespace(base=base, head=head, patch='patch', instance=task),
                              changed={'focal.py': [2]})
    path, counts = build_panel(sandbox, tmp_path / 'panel', b'independent witness')
    assert counts == {'partial_fix': 1, 'accepted_control': 2}
    for variant in json.loads(path.read_bytes())['variants']:
        subprocess.run(['git', 'apply', '--check', str(path.parent / variant['patch'])], cwd=head, check=True)
    exposed = (head / 'focal.py').read_bytes().replace(b'item is not None', b'bool(item)')
    key = ('focal.py', sha(b'focal.py\0' + exposed))
    held_out, held_out_counts = build_panel(sandbox, tmp_path / 'held-out', b'witness', training_edits={key})
    assert held_out_counts['partial_fix'] == 0
    assert json.loads(held_out.read_bytes())['excluded_training_edits'][0]['id'] == key[1]

    row = {'candidate': 'test.py', 'candidate_sha256': 'candidate', 'variants': {'bug': {'outcome': 'rejected'}}}
    variant = {'id': 'bug', 'role': 'partial_fix', 'status': 'calibrated'}
    manual = {'instance': 'example', 'base_commit': 'base', 'production_patch_sha256': 'same', 'image_id': 'image',
              'panel_sha256': 'manual', 'status': 'complete', 'candidates': [row], 'variants': [variant]}
    automatic = {**manual, 'panel_sha256': 'automatic', 'status': 'incomplete_panel',
                 'variants': [{**variant, 'status': 'calibration_failed'}]}
    evidence = comparison(manual, automatic)
    assert evidence['candidate_comparisons'][0]['detects_partial'] == {
        'manual': True, 'automatic': None, 'agrees': None,
    }
    assert evidence['detects_partial']['unmeasured'] == 1


def test_non_executable_edits_do_not_consume_the_partial_budget(tmp_path):
    from evalium.generation.review_probes import public_rivals

    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    prefix = "".join(f"v{i} = {i}\n" for i in range(12))
    noisy = "".join(f"# note {i}\nv{i} = {i}\n" for i in range(12))
    (base / "code.py").write_text(prefix + "x = 1\nsep = 2\ny = 1\n")
    (head / "code.py").write_text(noisy + "x = 3\nsep = 2\ny = 4\n")
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head), changed={"code.py": [25, 27]})
    proposals = public_rivals(box, limit=2, filter_equivalent=True)
    assert len(proposals) == 2
    assert {p.line for p in proposals.values()} == {25, 27}
    (base / "code.py").write_text(prefix + "x = 1\nsep = 2\ny = 4\n")
    assert not public_rivals(box, filter_equivalent=True)


def test_ranking_prioritizes_body_hits_only_after_success(tmp_path):
    from evalium.discrimination.automatic.runner import plan_for_frozen

    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    source = "".join(f"def f{i}():\n    return {i}\n\n" for i in range(6))
    (base / "ops.py").write_text(source)
    (head / "ops.py").write_text(source.replace("return ", "return 10 + "))
    task = SimpleNamespace(instance_id="demo", base_commit="base")
    obs = {"status": "passed", "test_body_coverage_measured": True,
           "test_body_changed_lines": {"ops.py": {"eligible": [2, 5, 8, 11, 14, 17], "hit": [17]}}}
    calls = []

    def observe(revision, source):
        calls.append((revision, source))
        return obs

    sandbox = SimpleNamespace(case=SimpleNamespace(base=base, head=head, patch="patch", instance=task),
                              changed={"ops.py": [2, 5, 8, 11, 14, 17]}, observe=observe)
    for name, status, measured, expected in [
        ("hit", "passed", True, 5),
        ("unmeasured", "passed", False, 0),
        ("failed", "error", True, 0),
    ]:
        obs.update(status=status, test_body_coverage_measured=measured)
        path, _ = plan_for_frozen(sandbox, tmp_path / name, b"witness", None, [])
        plan = json.loads(path.read_bytes())
        assert plan["witness_body_hits"] == ({"ops.py": [17]} if name == "hit" else {})
        patch = (path.parent / plan["variants"][0]["patch"]).read_text()
        assert f"+    return {expected}\n" in patch
    assert calls == [("head", b"witness")] * 3
