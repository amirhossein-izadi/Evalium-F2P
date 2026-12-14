"""Model-free assessment must preserve assignments and reject mixed evidence."""
import json
from types import SimpleNamespace

import pytest

from evalium.artifacts import write_json
from evalium.case import sha
from evalium.discrimination.automatic.proposals import procedural_variants
from evalium.discrimination.replay import feedback_edit_keys, shared_feedback_edit
from evalium.experiment.panel_batch import run_batch
from evalium.experiment.panel_report import build_report, _paired
from evalium.generation.review_probes import public_rivals
from evalium.study import read_frozen


def fixture(tmp_path):
    root, witnesses = tmp_path / "experiment", tmp_path / "witnesses"
    frozen = root / "frozen"
    frozen.mkdir(parents=True)
    witnesses.mkdir()
    (witnesses / "a.py").write_bytes(b"independent")
    write_json(root / "experiment.json", {"version": 1, "instances": ["a", "b", "c"],
               "models": [{"label": "model", "model": "m", "budget_usd": 1}]})
    entries = []
    for pr in ("a", "b"):
        test, report = frozen / (pr + ".py"), frozen / (pr + ".json")
        test.write_bytes(pr.encode())
        entry = {"instance": pr, "arm": "guided", "model": "m", "guided": True}
        write_json(report, {"generation": entry, "candidate_sha256": sha(test.read_bytes()), "instance": pr})
        entries.append({**entry, "candidate": test.name, "candidate_sha256": sha(test.read_bytes()),
                        "report": report.name, "report_sha256": sha(report.read_bytes())})
    write_json(frozen / "freeze.json", entries)
    return SimpleNamespace(experiment_dir=root, output=tmp_path / "out", witnesses=witnesses,
                           jobs=2, cache=tmp_path, resume=False)


def test_batch_resume_replays_only_unfinished_prs_and_preserves_denominator(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    calls = []

    def simulate(task):
        assert task.official and task.developer_dataset is None
        calls.append(task.instance_id)
        (task.output / "automatic").mkdir(parents=True)
        (task.output / "automatic/witness.py").write_bytes(task.witness.read_bytes())
        write_json(task.output / "automatic/panel.json", {"instance": task.instance_id, "witness": "witness.py", "variants": [],
                   "witness_sha256": sha(task.witness.read_bytes())})
        write_json(task.output / "automatic.json", {"instance": task.instance_id, "status": "insufficient_proposals"})

    monkeypatch.setattr("evalium.environments.swebench.require_swebench", lambda: None)
    monkeypatch.setattr("evalium.experiment.panel_batch.automatic_panel", simulate)
    statuses = run_batch(args)
    assert statuses == {"a": "insufficient_proposals", "b": "no_witness", "c": "no_candidate"}
    args.resume = True
    assert run_batch(args) == statuses
    assert calls == ["a"]
    report = build_report(args.experiment_dir, args.output)
    assert report["assigned"] == 3 and report["both_roles_calibrated"] == 0
    assert report["measurable_hardening_pairs"] == 0
    write_json(args.output / "panels/a/automatic.json", {"status": "complete"})
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        run_batch(args)
    (args.witnesses / "b.py").write_bytes(b"unregistered")
    with pytest.raises(ValueError, match="inputs or replay code"):
        run_batch(args)


def test_freeze_rejects_repeated_slot_and_symlink_even_for_matching_bytes(tmp_path):
    frozen = fixture(tmp_path).experiment_dir / "frozen"
    entries = read_frozen(frozen)
    write_json(frozen / "freeze.json", entries + entries[:1])
    with pytest.raises(ValueError, match="Duplicate frozen"):
        read_frozen(frozen)
    write_json(frozen / "freeze.json", entries)
    original = frozen / "a.py"
    original.rename(tmp_path / "a.py")
    original.symlink_to(tmp_path / "a.py")
    with pytest.raises(ValueError, match="Frozen candidate"):
        read_frozen(frozen)


def test_legacy_training_edit_is_recognized_with_formatting_changes(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir()
    head.mkdir()
    (base / "f.py").write_text("x=1\ny=2\nz=3\n")
    (head / "f.py").write_text("x=2\ny=2\nz=4\n")
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head), changed={"f.py": [1, 3]})
    rival = next(iter(public_rivals(box).values()))
    edit = rival.describe()
    report = {"hardening": {"offered_edits": [edit]}}
    keys = feedback_edit_keys(report, box)
    edit["id"] = "unverifiable"
    with pytest.raises(ValueError, match="identity"):
        feedback_edit_keys(report, box)
    (head / "f.py").write_bytes(rival.content + b"# whitespace\n")
    assert shared_feedback_edit(head, keys)


def test_panel_omissions_are_individual_edits_on_changed_lines_only(tmp_path):
    source = b"def f(a, b):\n    clean = a.strip().strip('!')\n    return clean or b\n"
    (tmp_path / "module.py").write_bytes(source)
    box = SimpleNamespace(case=SimpleNamespace(head=tmp_path), changed={"module.py": [2, 3]})
    cases = {after for _, _, after, role, _ in procedural_variants(box) if role == "partial_fix"}
    assert len(cases) == 4
    assert source.replace(b"a.strip().strip('!')", b"a.strip('!')") in cases
    assert source.replace(b"clean or b", b"(clean)") in cases
    box.changed["module.py"] = [1]
    assert not list(procedural_variants(box))


def test_pairs_require_same_draft_and_budget(tmp_path):
    model = SimpleNamespace(model="m", label="m")
    matched = {}
    for arm in ("guided", "judge"):
        stage = tmp_path / "models" / "m" / "pr" / arm
        stage.mkdir(parents=True)
        protocol = {"arm": arm, "draft_sha256": "abc", "draft_conversation": "same",
                    "common_coverage_targets": {}, "prompts": {}}
        write_json(stage / "protocol.json", protocol)
        write_json(stage / "usage.json", {"dispatch_count": 1, "dispatch_limit": 3, "model": "m",
                                          "calls": [{}], "usage_complete": True})
        if arm == "judge":
            write_json(stage / "behavior-review.json", {"model": "m", "dispatches": 1})
        row = {"reference_eligible": True, "validation_profile": {"balanced_accuracy_bounds": [0.25, 0.75]}}
        matched["m", arm] = (row, {"generation": {"protocol": protocol}, "hardening": {"attempts": []}}, True)
    assert _paired(tmp_path, "pr", model, matched, 3, [])["hardening_minus_guided_ba_bounds"] == [-0.5, 0.5]
    with pytest.raises(ValueError, match="budget"):
        _paired(tmp_path, "pr", model, matched, 4, [])
    protocol["draft_sha256"] = "different"
    with pytest.raises(ValueError, match="draft"):
        _paired(tmp_path, "pr", model, matched, 3, [])


def test_equivalent_truth_control_is_limited_to_conditional_context(tmp_path):
    source = b"def f(x):\n    if x:\n        return x\n    return []\n"
    (tmp_path / "module.py").write_bytes(source)
    box = SimpleNamespace(case=SimpleNamespace(head=tmp_path), changed={"module.py": [2, 3, 4]})
    controls = [after for _, _, after, _, recipe in procedural_variants(box) if recipe == "equivalent_truth_test"]
    assert controls == [source.replace(b"if x:", b"if (not not (x)):")]


def test_disagreement_is_role_aware_and_never_credits_an_inconclusive_test():
    from evalium.experiment.panel_report import _disagreements

    variants = [{"id": name, "role": role, "status": "calibrated"} for name, role in
                (("gap", "partial_fix"), ("alt", "accepted_control"), ("broken", "partial_fix"))]
    guided = {"variants": {"gap": {"outcome": "accepted"}, "alt": {"outcome": "accepted"}}}
    harder = {"variants": {v["id"]: {"outcome": "rejected"} for v in variants}}
    effects = _disagreements(variants, guided, harder)
    assert effects["by_role"] == {"partial_fix": {"hardening_only": 1, "unmeasured": 1},
                                  "accepted_control": {"guided_only": 1}}
    assert [row["variant"] for row in effects["differences"]] == ["gap", "alt"]


def test_cached_reference_cannot_replace_observations():
    from evalium.experiment.panel_report import _check_reference

    panel = {"baseline": [{"revision": side, "status": "passed"} for side in ("base", "head")],
             "with_candidate": {"status": "passed", "revision": "head", "panel": {"status": "passed"}},
             "passed": True}
    observations = [{"revision": side, "status": "passed", "test": "test_it"}
                    for side in ("base", "head")] * 3
    with pytest.raises(ValueError, match="flag differs"):
        _check_reference({"observations": observations, "p2p": panel, "behavioral_candidate": True})
    with pytest.raises(ValueError, match="incomplete"):
        _check_reference({"observations": observations[:-1], "p2p": panel, "behavioral_candidate": True})


def test_post_freeze_marker_scan_needs_verified_input_and_all_assignments(tmp_path, monkeypatch):
    from evalium.leakage import developer_markers
    from evalium.leakage.markers import _tokens
    from evalium.leakage.audit import audit_experiment
    pa = pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq

    args = fixture(tmp_path)
    root = args.experiment_dir
    dataset = tmp_path / "verified.parquet"
    with pytest.raises(ValueError, match="sealed candidate"):
        developer_markers.sealed_markers(root, dataset)
    manifest = json.loads((root / "experiment.json").read_bytes())
    manifest["instances"] = ["a", "b"]
    write_json(root / "experiment.json", manifest)
    frozen = root / "frozen"
    entries = read_frozen(frozen)
    for entry in entries:
        path = frozen / entry["report"]
        write_json(path, {**json.loads(path.read_bytes()), "base_commit": "pinned", "patch_sha256": sha(b"delta")})
        entry["report_sha256"] = sha(path.read_bytes())
    write_json(frozen / "freeze.json", entries)
    private = "def test_deliberately_unusual_developer_only_selector_123456():"
    pq.write_table(pa.Table.from_pylist([
        {"instance_id": pr, "base_commit": "pinned", "patch": "delta", "test_patch": "+++ b/test.py\n+" + private,
         "FAIL_TO_PASS": '["label_long"]'} for pr in ("a", "b")]), dataset)
    with pytest.raises(ValueError, match="digest"):
        developer_markers.sealed_markers(root, dataset)
    monkeypatch.setattr(developer_markers, "VERIFIED_PARQUET_SHA256", sha(dataset.read_bytes()))
    markers = developer_markers.sealed_markers(root, dataset)
    tokens, lines = _tokens(root, extra=markers)
    assert private in lines and "label_long" in tokens
    (root / "models").mkdir()
    (root / "models/selected.py").write_text(private)
    report = audit_experiment(root, developer_dataset=dataset)
    assert report["status"] == "findings" and not report["developer_markers_checked"]
    assert any("unassigned generator evidence" in gap for gap in report["evidence_gaps"])
    for pr in ("a", "b"):
        stage = root / "models/model" / pr / "draft"
        stage.mkdir(parents=True)
        (stage / "candidate-1.py").write_text(private if pr == "a" else "pass")
    report = audit_experiment(root, developer_dataset=dataset)
    assert report["developer_markers_checked"]
    assert report["developer_scope"]["a"]["status"] == "findings"
    assert report["developer_scope"]["b"]["status"] == "checked"
    write_json(root / "experiment.json", {**manifest, "instances": ["a", "b", "c"]})
    partial = audit_experiment(root, developer_dataset=dataset)
    assert not partial["developer_markers_checked"]
    assert partial["developer_scope"]["a"]["sealed"]
    assert partial["developer_scope"]["c"]["status"] == "insufficient_evidence"
    assert not (root / "developer").exists()


def test_second_witness_is_pinned_and_cannot_fall_back_to_single(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    args.confirmations = tmp_path / "second"
    args.confirmations.mkdir()
    args.witness_ranked = True
    monkeypatch.setattr("evalium.environments.swebench.require_swebench", lambda: None)
    assert run_batch(args)["a"] == "no_confirmation"
    assert build_report(args.experiment_dir, args.output)["instances"]["a"]["status"] == "no_confirmation"
    args.resume = True
    (args.confirmations / "a.py").write_bytes(b"new confirmation")
    with pytest.raises(ValueError, match="inputs or replay code"):
        run_batch(args)
    args.confirmations = args.witnesses
    with pytest.raises(ValueError, match="separate confirmation"):
        run_batch(args)
