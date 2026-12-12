from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evalium.artifacts import write_json
from evalium.benchmark import generation_arms
from evalium.case import sha
from evalium.generation.assertion_repair import propose
from evalium.generation.hardening import Hardening
from evalium.generation.prompts.rendering import prompt_manifest
from evalium.generation.tools.submission import CandidateReviewer
from evalium.leakage.inventory import _hardening_errors
from evalium.sandbox import reference_verdict

BASE = b"""from example import convert
class Checks:
    def test_public(self):
        value = convert(1)
        self.assertEqual(value, 2)
"""
REVISION = BASE + b"""        bad = convert(None)
        derived = bad.id
        self.assertEqual(derived, 3)
        valid = convert(2)
        self.assertEqual(valid, 4)
"""


def observations(line=6):
    before = dict(revision="base", status="assertion_failure", in_test_body=True, test_line=5,
                  exception="AssertionError", test="test_public", failure_fingerprint="base")
    after = dict(revision="head", status="error", in_test_body=True, test_line=line,
                 exception="TypeError", test="test_public", failure_fingerprint="message")
    if not line:
        after = dict(revision="head", status="passed", test="test_public")
    return [before, after, before.copy(), after.copy()]


def test_transitive_removal_keeps_incumbent_and_remaining_oracle_verbatim():
    fixed = propose(BASE, REVISION, observations())
    assert fixed.source == BASE + b"        valid = convert(2)\n        self.assertEqual(valid, 4)\n"
    assert fixed.evidence["removed_lines"] == [[6, 6], [7, 7], [8, 8]]


def test_single_failed_assertion_keeps_shared_setup_and_other_check():
    source = BASE + b"        n = convert(2)\n        self.assertEqual(n, 5)\n        self.assertTrue(n > 2)\n"
    obs = observations(7)
    for r in obs[1::2]:
        r.update(status="assertion_failure", exception="AssertionError")
    repaired = propose(BASE, source, obs)
    assert b'n = convert(2)' in repaired.source and b'n > 2' in repaired.source
    assert b'n, 5' not in repaired.source


@pytest.mark.parametrize("change", [
    {"failure_fingerprint": "different"}, {"test_line": 7}, {"in_test_body": False},
    {"status": "timeout"}, {"failure_fingerprint": None}, {"exception": "ImportError"},
    {"subtest_failure_digest": "subtest"}, {"test": "test_other"},
])
def test_unstable_or_unsafe_head_is_never_repaired(change):
    obs = observations()
    obs[-1].update(change)
    assert propose(BASE, REVISION, obs) is None


@pytest.mark.parametrize("source,line", [
    (REVISION, 5), (REVISION.replace(b"value, 2", b"value, 9"), 6),
    (REVISION.replace(b"bad =", b"value ="), 6),
    (REVISION.replace(b"bad =", b"bad = 1; bad ="), 6),
    (BASE + b"        self.assertTrue(False)\n", 6),
    (REVISION.replace(b"bad = convert(None)", b"if True: bad = convert(None)"), 6),
    (REVISION.replace(b"derived = bad.id", b"save(bad)"), 6),
    (REVISION.replace(b"from example", b"from another"), 6),
])
def test_cannot_weaken_anchor_or_slice_ambiguous_edits(source, line):
    assert propose(BASE, source, observations(line)) is None


def test_opt_in_is_guarded_and_hashed():
    for judge, protocol in [(False, "hardening"), (True, "matched")]:
        with pytest.raises(ValueError):
            generation_arms(judge=judge, refinement_protocol=protocol, writer_interventions=["isolated_assertions"])
    opts = dict(refinement_protocol="hardening", judge=True)
    old = prompt_manifest("testing", **opts)
    new = prompt_manifest("testing", writer_interventions=["isolated_assertions"], **opts)
    assert "assertion_repair.py" in new["selection_sha256"] and "isolated_assertions.md" in new["asset_sha256"]
    assert "assertion_repair.py" not in old["selection_sha256"]


@pytest.mark.parametrize("retained", [True, False])
def test_real_loop_validates_repairs_preserves_prior_detections_and_audits(tmp_path, retained):
    def verify(source, repeats):
        assert repeats == 2
        return reference_verdict(observations(6 if source == REVISION else None), None)

    ok = {"revision": "head", "status": "passed", "panel": {"status": "passed"}}
    box = SimpleNamespace(verify=verify, observe=lambda *a: ok)
    reviewer = CandidateReviewer(box, tmp_path, False)
    writer = SimpleNamespace(_dispatches=[], _call_limit=1)
    branch = SimpleNamespace(agent=SimpleNamespace(llm=writer), send_message=lambda _: None)

    def append(source):
        path = f"candidate-{len(reviewer.attempts) + 1}.py"
        (tmp_path / path).write_bytes(source)
        reviewer.attempts.append(dict(artifact=path, behavior="example", sha256=sha(source), **verify(source, 2)))

    def submit(_):
        writer._dispatches.append({})
        append(REVISION)
        return True

    def observe(worker, source, test):
        detected = (worker == "prior" and (source == BASE or retained)) or (worker == "new" and source != BASE)
        r = observations()[0] if detected else observations(None)[1]
        return {"outcome": "rejected" if detected else "accepted", "runs": [{**r, "revision": "head"}] * 2}

    append(BASE)
    rivals = {k: SimpleNamespace(path="demo.py", content=b"a=1", name=k, describe=lambda k=k: {"id": k})
              for k in ("prior", "new")}
    engine = Hardening(box, tmp_path, rivals=rivals, isolated=True)

    from contextlib import contextmanager

    @contextmanager
    def variant(_, rival):
        yield SimpleNamespace(observe=box.observe, name=rival.name)

    with patch("evalium.generation.hardening.variant_worker", variant), \
         patch("evalium.generation.hardening.observe_twice", lambda w, s, t: observe(w.name, s, t)), \
         patch("evalium.generation.hardening.run_turn", submit):
        engine.run(branch, reviewer, "review")
    assert len(writer._dispatches) == 1 and len(reviewer.attempts) == 3
    assert engine.rows[-1]["promotion"]["promoted"] is retained
    import json
    ledger = json.loads((tmp_path / "hardening.json").read_bytes())
    assert ledger["selected"] == ("repair-1.py" if retained else "candidate-1.py")
    (tmp_path / "selected.py").write_bytes((tmp_path / ledger["selected"]).read_bytes())
    write_json(tmp_path / "report.json", {"hardening": ledger, "candidate_sha256": ledger["selected_sha256"],
               "generation": {"selected": ledger["selected"], "protocol": {"writer_interventions": ["isolated_assertions"]}}})
    assert not _hardening_errors(tmp_path)
    reviewer.attempts[-1]["assertion_repair"]["head_failure_line"] = 10
    reviewer.save_screening()
    assert _hardening_errors(tmp_path)


def test_interleaved_assertions_can_be_repaired_without_deleting_prior_checks():
    anchor = BASE + b"        self.assertGreater(value, 1)\n"
    source = BASE + b"        self.assertTrue(value > 0)\n        self.assertFalse(value)\n" + anchor[len(BASE):]
    assert propose(anchor, source, observations(7)).source == source.replace(b"        self.assertFalse(value)\n", b"")
    assert propose(anchor, source, observations(8)) is None
    assert propose(anchor, source.replace(b"self.assertTrue(value > 0)", b"value = convert(3)"), observations(7)) is None
    assert propose(anchor, source.replace(b"self.assertGreater(value, 1)", b"self.assertGreater(value, 0)"), observations(7)) is None
