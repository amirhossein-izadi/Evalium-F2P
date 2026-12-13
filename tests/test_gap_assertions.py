from types import SimpleNamespace

import pytest

from evalium.benchmark import generation_arms
from evalium.generation.gap_assertions import edit_contrast, verify_gain
from evalium.generation.hardening import promotion, route_review
from evalium.generation.prompts import prompt_manifest
from evalium.generation.training_edits import training_rivals

FLAGS = ("adaptive_hardening", "hardening_v2", "writer_hardening", "guided_fallback",
         "targeted_rivals", "gap_assertions")


def test_standalone_writer_has_no_reviewer():
    arms = generation_arms(refinement_protocol="hardening", writer_interventions=FLAGS)
    assert arms == ["baseline", "guided", "hardening_control"]
    assert route_review("review_gap", arms[-1], FLAGS) == "unreviewed_gap"
    manifest = prompt_manifest("testing", "hardening", writer_interventions=FLAGS)
    assert manifest["gap_assertions_sha256"] and manifest["targeted_rivals_sha256"]
    with pytest.raises(ValueError):
        generation_arms(refinement_protocol="hardening", writer_interventions=FLAGS, judge=True)
    with pytest.raises(ValueError):
        generation_arms(refinement_protocol="hardening", writer_interventions=(*FLAGS, "contract_hardening"))


def sandbox(tmp_path, before, after):
    base, head = tmp_path / "before", tmp_path / "after"
    for directory, code in [(base, before), (head, after)]:
        directory.mkdir()
        (directory / "a.py").write_text(code)
    return SimpleNamespace(case=SimpleNamespace(base=base, head=head),
                           changed={"a.py": set(range(1, len(after.splitlines())+1))})


def test_specific_edits_keep_falsy_and_sign_cases_distinct(tmp_path):
    src = "def f(x):\n    if x is not None:\n        return abs(x) < 3\n"
    box = sandbox(tmp_path, "def f(x): return True\n", src)
    edits = training_rivals(box, targeted=True)
    assert len(edits) == 3
    assert {r.change for r in edits.values()} == {
        "toggle comparison boundary", "conflate absent and falsy values", "ignore magnitude for negative inputs"}
    for rival in edits.values():
        diff, = edit_contrast(src.encode(), rival)["contrast"]
        assert diff["fixed"] == src.splitlines()[rival.line-1]
        assert diff["edit"] != diff["fixed"]


def test_no_boolean_stub_or_relinked_branch_as_a_gap(tmp_path):
    old = "def f(x):\n    if x == 1: return 1\n    if x == 2: return 2\n    x += 1\n    return 0\n"
    new = old.replace("if x == 2", "elif x == 2").replace("return 0", "return -1")
    excluded = []
    edits = training_rivals(sandbox(tmp_path, old, new), exclusions=excluded, targeted=True)
    assert any(e["risks"][0]["reason"] == "branch_relink_only" for e in excluded)
    assert edits and all(e.line == 5 for e in edits.values())


def test_repeated_rejection_must_land_on_added_check(tmp_path):
    before = b"class T:\n    def test_f(self):\n        self.assertTrue(f(2))\n"
    (tmp_path/"a").write_bytes(before)
    old = dict(reference_eligible=True, artifact="a", outcomes={"r": "accepted"})
    new = dict(reference_eligible=True, artifact="b", outcomes={"r": "rejected"})
    decision = promotion(old, new)

    def check(code, lines):
        (tmp_path/"b").write_bytes(code)
        new["observations"] = {"r": [{"test_line": line} for line in lines]}
        return verify_gain(decision, tmp_path, old, new)

    valid = before + b"        result = f(0)\n        self.assertFalse(result)\n"
    assert check(valid, [5, 5])["assertion_lines"] == {"r": [5, 5]}
    assert not check(valid, [4, 5])["promoted"]
    assert not check(valid.replace(b"f(2)", b"f(7)"), [5, 5])["promoted"]
    assert not check(valid.replace(b"f(0)", b"False"), [5, 5])["promoted"]
    assert not check(valid, [])["promoted"]


def test_no_gap_from_reformatting_or_comment(tmp_path):
    from evalium.generation.gap_edits import substantive_lines

    assert substantive_lines(b'x = "a b"\n', b'x = "ab"\n', {1}) == {1}
    assert not substantive_lines(b'    return (p % q)', b'    return p%q', {1})
    old = "def f(a,b):\n    return (a % b)\n"
    box = sandbox(tmp_path, old, old.replace("(a % b)", "a%b # same"))
    assert not training_rivals(box, targeted=True)


def test_public_import_extension_cannot_shadow_prior_names():
    from evalium.generation.gap_assertions import _new_checks

    old = b"from lib import f, g\nclass T:\n    def test_one(self):\n        self.assertEqual(f(1), g(1))\n"
    extra = b"        self.assertEqual(f(2), transform(g(2)))\n"
    valid = old.replace(b"f, g", b"f, transform, g") + extra
    assert _new_checks(old, valid) == {5}
    for bad in (b"g, transform, f", b"f, g, h as transform", b"f, g, transform, f",
                b"f, g, transform, unused", b"f, g, transform, T"):
        assert not _new_checks(old, old.replace(b"f, g", bad) + extra)
    assert not _new_checks(old, valid.replace(b"from lib", b"from other"))
    assert not _new_checks(old, valid.replace(b"transform", b"_internal"))
    assert not _new_checks(old, valid.replace(b"transform", b"len"))


def test_calculating_a_fresh_expected_value_does_not_hide_an_unconditional_check():
    from evalium.generation.gap_assertions import _new_checks

    old = b"class T:\n    def test_f(self):\n        self.assertTrue(f(2))\n"
    body = (b"        if flag:\n            expected = start + 1\n"
            b"        else:\n            expected = start - 1\n"
            b"        self.assertEqual(f(0), expected)\n")
    assert _new_checks(old, old + body) == {8}
    for mutation in (body.replace(b"expected", b"self"), body.replace(b"start", b"expected"),
                     body.replace(b"start - 1", b"alter()"), body.replace(b"expected = start -", b"other = start -"),
                     body.replace(b"expected = start + 1", b"return"),
                     body.replace(b"expected = start + 1", b"self.assertTrue(f(1))")):
        assert not _new_checks(old, old + mutation)
