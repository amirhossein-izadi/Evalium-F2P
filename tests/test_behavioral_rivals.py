import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from evalium.case import sha
from evalium.discrimination.replay import feedback_edit_keys
from evalium.generation.hardening import Hardening, review_policy
from evalium.generation.interventions import validate_hardening
from evalium.generation.review_probes import Rival
from evalium.generation.rival_inputs import executable_tree, siblings
from evalium.generation.rival_validation import qualify, verify_qualification
from evalium.generation.training_edits import training_rivals


SOURCE = b"class T:\n    def test_f(self):\n        self.assertEqual(render('a'), 'a')\n"


def test_explicit_writer_only_policy():
    with pytest.raises(ValueError):
        validate_hardening({"behavioral_rivals", "adaptive_hardening"})
    validate_hardening({"behavioral_rivals", "targeted_rivals", "adaptive_hardening",
                        "writer_hardening", "guided_fallback", "gap_assertions"})


def test_only_executable_variants_consume_slots(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    for path, doc, body in [(base, "before", "x"), (head, "after", "str(x)")]:
        path.mkdir()
        (path / "a.py").write_text(f'def render(x):\n    """{doc}"""\n    # gap\n    return {body}\n')
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head), changed={"a.py": {2, 4}})
    edits = training_rivals(box, targeted=True, behavioral=True)
    assert len(edits) == 2
    assert {r.line for r in edits.values()} == {4}
    assert executable_tree('def f():\n    "old"\n    return 1') == executable_tree('def f():\n    return 1')


def test_consistent_boundary_inputs_without_copying_observed_output():
    code, = siblings(SOURCE)
    assert code[0] == SOURCE.replace(b"'a'", b"' a '")
    number = SOURCE.replace(b"render('a'), 'a'", b"render(7), '7'")
    assert next(siblings(number))[0].endswith(b"render(0), '0')\n")
    assert not list(siblings(SOURCE.replace(b"render('a')", b"render()")))


def observation(revision="head", fails=False, line=3):
    result = dict(status="passed", test="test_f", revision=revision)
    if fails:
        result.update(status="assertion_failure", exception="AssertionError", failure_fingerprint="failure",
                      test_line=line, in_test_body=True)
    return result


@pytest.mark.parametrize("mode", ["qualified", "unstable", "wrong_line", "no_flip", "failed_joint", "timeout"])
def test_witness_gate_and_replay(mode, monkeypatch, tmp_path):
    def verify(source, repeats):
        assert repeats == 2 and source != SOURCE
        return dict(behavioral_candidate=mode != "no_flip",
                    observations=[observation("base", mode != "no_flip"), observation()] * 2)

    def observe(side, source, how):
        return dict(observation(), panel=dict(status="failed" if mode == "failed_joint" else "passed"))

    fail = observation(fails=True, line=2 if mode == "wrong_line" else 3)
    runs = [fail, observation() if mode == "unstable" else fail]
    if mode == "timeout":
        runs = [dict(fail, status="timeout")]*2
    worker = SimpleNamespace(observe=lambda *_: runs.pop())
    monkeypatch.setattr("evalium.generation.rival_validation.variant_worker", lambda *_: nullcontext(worker))
    edit = Rival("a.py", 3, "strip", b"def render(x): return x.strip()")
    key = edit.describe()["id"]
    previous = Rival("a.py", 3, "lost", b"def render(x): return None")
    keep = previous.describe()["id"]
    box = SimpleNamespace(verify=verify, observe=observe)
    policy = Hardening(box, tmp_path, rivals={key: edit, keep: previous})
    policy.controls = {k: observation() for k in (key, keep)}
    (tmp_path / "a").write_bytes(SOURCE)
    anchor = dict(artifact="a", sha256=sha(SOURCE), behavioral_candidate=True, observations=[observation()])
    row = dict(artifact="a", sha256=sha(SOURCE), reference_eligible=True,
               head_joint=dict(observation(), panel={"status": "passed"}),
               outcomes={key: "accepted", keep: "rejected"},
               observations={key: [observation()]*2, keep: [observation(fails=True)]*2})
    result = qualify(policy, row, anchor)
    assert (review_policy(result, policy.controls) == "review_gap") == (mode == "qualified")
    assert keep in policy.rivals and (key in policy.rivals) == (mode == "qualified")
    policy.rows.append(result)
    policy.save(result)
    ledger = json.loads((tmp_path / "hardening.json").read_text())
    verify_qualification(tmp_path, ledger, anchor)
    assert ("a.py", key) in feedback_edit_keys({"hardening": ledger})
    ledger["qualification"]["probes"][0]["sha256"] = "unbound"
    with pytest.raises(ValueError):
        verify_qualification(tmp_path, ledger, anchor)


def test_only_literal_fixtures_reusing_a_known_base_can_supply_new_assertions():
    from evalium.generation.gap_assertions import _new_checks

    old = (b"class T:\n    def test_f(self):\n        class Sample(api.Kind):\n"
           b"            A = 'a', 'title'\n        self.assertEqual(render(Sample.A), 'a')\n")
    extra = (b"        class Fresh(api.Kind):\n            B = ' b ', 'label'\n"
             b"        self.assertEqual(render(Fresh.B), ' b ')\n")
    assert not _new_checks(old, old + extra)
    assert _new_checks(old, old + extra, allow_fixtures=True) == {8}
    for bad in (extra.replace(b"api.Kind", b"other.Kind"), extra.replace(b"Fresh", b"Sample"),
                extra.replace(b"Fresh", b"self"), extra.replace(b"Fresh.B", b"Sample.A"),
                extra.replace(b"'label'", b"side_effect()"), extra.replace(b"B =", b"__new__ ="),
                extra.replace(b"class Fresh", b"@modify\n        class Fresh"),
                extra.replace(b"api.Kind", b"api.Kind, metaclass=M")):
        assert not _new_checks(old, old + bad, allow_fixtures=True)


def test_two_probe_slots_cover_different_input_families():
    source = SOURCE + (b"        self.assertEqual(render('b'), 'b')\n"
                       b"        self.assertEqual(render(4), '4')\n")
    first, second = siblings(source)
    assert first[1]["to"] == " a "
    assert second[1]["to"] == 0
    assert second[0].endswith(b"render(0), '0')\n")
    assert not list(siblings(source, limit=0))
