import ast
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from evalium.case import sha
from evalium.discrimination.automatic import build_panel, comparison
from evalium.generation.edit_bindings import stranded_reads
from evalium.discrimination.replay import feedback_edit_keys, measure, shared_feedback_edit
from evalium.generation.edit_identity import tree_id


def test_backup_candidates_replace_invalid_local_undos(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    (base / "f.py").write_text("def f(x):\n    n = x\n    return n\n")
    (head / "f.py").write_text("def f(x):\n    scale = 2\n    n = x\n    return n * scale\n")
    task = SimpleNamespace(instance_id="fixture", base_commit="a")
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head, instance=task, patch="patch"),
                          changed={"f.py": [2, 4]})
    path, counts = build_panel(box, tmp_path / "out", b"independent", partial_limit=1)
    plan = json.loads(path.read_bytes())
    assert counts["partial_fix"] == 1
    assert plan["excluded_binding_risks"][0]["risks"][0]["name"] == "scale"
    assert "+    return n\n" in (path.parent / plan["variants"][0]["patch"]).read_text()


def test_binding_checks_are_scoped_and_do_not_assume_parameters_are_unbound():
    tree = ast.parse("def f(x):\n    n = x\n    return n\n")
    broken = ast.parse("def f(x):\n    print(n)\n    n = x\n    return n\n")
    assert next(stranded_reads(tree, broken))["reason"] == "load_before_binding"
    for src in ("def f(n):\n    return n", "def g(x):\n    return n",
                "def f(x):\n    from z import n\n    return n"):
        assert not list(stranded_reads(tree, ast.parse(src)))


def test_formatted_training_edit_excluded_from_generation_and_manual_replay(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    (base / "a.py").write_text("x = 0\ny = 1\nz = 0\n")
    (head / "a.py").write_text("x = 1\ny = 1\nz = 1\n")
    training = b"x=0\ny=1\nz=1\n"
    edits = feedback_edit_keys({"behavioral_selection": {"offered_edits": [
        {"id": sha(b"a.py\\0"+training), "path": "a.py", "tree_id": tree_id("a.py", training)}]}})
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head, patch="patch",
                          instance=SimpleNamespace(instance_id="demo", base_commit="a")), changed={"a.py": [1, 3]})
    plan, _ = build_panel(box, tmp_path / "auto", b"witness", training_edits=edits)
    assert json.loads(plan.read_bytes())["excluded_training_edits"][0]["reason"] == "same_ast"
    assert not shared_feedback_edit(head, edits)
    (head / "a.py").write_text("x = 0\ny = 1\nz = 1  # another formatting\n")
    assert shared_feedback_edit(head, edits)


def test_no_self_witness_or_repeated_patch(tmp_path):
    task = SimpleNamespace(instance_id="fixture", base_commit="a")
    box = SimpleNamespace(case=SimpleNamespace(instance=task, patch="patch"))
    (tmp_path / "witness").write_bytes(b"test")
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"instance": "fixture", "base_commit": "a", "patch_sha256": sha(b"patch"),
                                 "witness": "witness", "witness_sha256": sha(b"test"), "variants": [
        {"id": "first", "role": "partial_fix", "sha256": sha(b"edit")},
        {"id": "second", "role": "accepted_control", "sha256": sha(b"edit")},
    ]}))
    with pytest.raises(ValueError, match="witness duplicates"):
        measure(box, panel, tmp_path, [{"candidate_sha256": sha(b"test")}])
    with pytest.raises(ValueError, match="Duplicate panel"):
        measure(box, panel, tmp_path, [])


def test_panel_agreement_uses_distinct_candidates_and_preserves_unknowns():
    manual = {"instance": "pr", "base_commit": "base", "production_patch_sha256": "patch", "image_id": "image",
              "status": "complete", "panel_sha256": "original", "variants": [
                  {"id": "bug", "role": "partial_fix", "status": "calibrated"}],
              "candidates": [{"candidate": key, "report_sha256": key, "candidate_sha256": "body",
                              "reference_eligible": True, "variants": {"bug": {"outcome": "rejected"}},
                              "validation_profile": {"joint_validation": False}} for key in ("a", "b")]}
    automatic = deepcopy(manual)
    report = comparison(manual, automatic)
    assert len(report["candidate_comparisons"]) == 2
    assert report["detects_partial"]["agreements"] == 1
    assert report["joint_validation"]["agreements"] == 1
    automatic["candidates"][0]["variants"]["bug"]["outcome"] = "accepted"
    assert comparison(manual, automatic)["detects_partial"]["unmeasured"] == 1
    automatic["candidates"][0]["report_sha256"] = "other"
    with pytest.raises(ValueError, match="different frozen"):
        comparison(manual, automatic)


def test_broken_preexisting_panel_never_runs_witness_on_bad_variant(tmp_path):
    from dataclasses import dataclass
    from pathlib import Path
    from unittest.mock import Mock, patch

    @dataclass
    class Case:
        instance: object
        head: Path
        patch: str = "edit"

    head = tmp_path / "head"
    head.mkdir()
    case = Case(SimpleNamespace(instance_id="pr", base_commit="a", panel=[]), head)
    box = SimpleNamespace(case=case, image="pinned", platform=None, python="python", native_panel=None)
    (tmp_path / "w.py").write_bytes(b"witness")
    variants = []
    for i, role in enumerate(("partial_fix", "accepted_control")):
        delta = f"edit {i}".encode()
        (tmp_path / role).write_bytes(delta)
        variants.append(dict(id=role, role=role, patch=role, sha256=sha(delta)))
    panel = dict(instance="pr", base_commit="a", patch_sha256=sha(b"edit"), witness="w.py",
                 witness_sha256=sha(b"witness"), variants=variants)
    (tmp_path / "p.json").write_text(json.dumps(panel))
    reference = dict(behavioral_candidate=True, p2p={"passed": True}, observations=[{"test": "t"}])
    worker = Mock()
    worker.observe.return_value = {"status": "panel_failure"}
    with patch("evalium.evaluation.final_score", return_value=reference), \
            patch("evalium.discrimination.replay.Sandbox", return_value=worker), \
            patch("evalium.discrimination.replay.subprocess.run", return_value=SimpleNamespace(returncode=0)):
        report = measure(box, tmp_path / "p.json", tmp_path, [])
    assert report["status"] == "incomplete_panel"
    assert worker.observe.call_count == 2
    assert all(row["witness_outcome"] == "not_run" for row in report["variants"])


def test_single_witness_rejects_reformatted_or_tampered_candidate(tmp_path):
    box = SimpleNamespace(case=SimpleNamespace(
        instance=SimpleNamespace(instance_id="fixture", base_commit="a"), patch="patch"), image="img")
    (tmp_path / "witness").write_bytes(b"test()")
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"instance": "fixture", "base_commit": "a", "patch_sha256": sha(b"patch"),
                                 "witness": "witness", "witness_sha256": sha(b"test()"), "variants": [
        {"id": "first", "role": "partial_fix", "sha256": sha(b"edit")},
        {"id": "second", "role": "accepted_control", "sha256": sha(b"control")},
    ]}))
    candidate = tmp_path / "candidate.py"
    candidate.write_bytes(b"test( )  # same AST")
    rows = [dict(candidate=candidate.name, candidate_sha256=sha(candidate.read_bytes()))]
    with pytest.raises(ValueError, match="Witness duplicates"):
        measure(box, panel, tmp_path, rows)
    candidate.write_bytes(b"changed()")
    with pytest.raises(ValueError, match="Frozen candidate changed"):
        measure(box, panel, tmp_path, rows)
