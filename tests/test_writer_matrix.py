"""Public matrix API using the real SDK, synthetic replies and a counted screen."""
import json

import pytest

from evalium.config.profiles.catalog import PLANNED
from evalium.config.matrix import WriterMatrix
from test_design_comparison import PLAN, read, run, submit

READY = ("ready_to_write_test", PLAN)
DONE = ("finish", {"message": "done"})
A = dict(label="A", writer_profile="phased-v1")
B = dict(label="B", writer_interventions=PLANNED)
C = dict(label="C", writer_profile="contract-pair-v1")


def execute(root, study, actions, order=None):
    return run(root, actions, manifest=study, order=order)


def test_same_recipe_independent_unless_opted_in(tmp_path):
    study = WriterMatrix(variants=[A, B])
    histories, calls = execute(tmp_path, study, [READY, submit("one"), DONE, READY, submit("two"), DONE])
    assert len(calls) == 6
    assert histories["A"]["guided"][0]["sha256"] != histories["B"]["guided"][0]["sha256"]


def test_nested_sharing_and_independent_control(tmp_path):
    study = WriterMatrix(variants=[A, C, B, dict(A, label="control")], reuse_common_stages=[
        dict(members=["A", "B", "C"], through="plan"), dict(members=["A", "B"], through="draft")])
    assert study.explain()["B"] == dict(context="A", plan="A", draft="A", repair="B")
    histories, calls = execute(tmp_path, study, [
        READY, submit("broken"), submit("fixed_a"), DONE, submit("other"), DONE,
        submit("fixed_b"), DONE, READY, submit("independent"), DONE])
    assert len(calls) == 11
    assert "test_broken" in str(calls[6]["messages"])
    assert "fixed_a" not in str(calls[6]["messages"])
    assert "test_broken" not in str(calls[4]["messages"])
    assert len({histories[name]["guided"][0]["sha256"] for name in histories}) == 4
    receipt = read(tmp_path / "comparison.json")
    assert receipt["physical_dispatches"] == 11
    assert receipt["logical_dispatches"] == 14
    assert receipt["branches"]["B"]["stages"]["draft"]["physical_tokens"]["prompt_tokens"] == 55
    audit(tmp_path)


def audit(root):
    from evalium.leakage.matrix import verify_matrix
    from evalium.leakage import audit_experiment

    verify_matrix(root, [], read(root / "comparison-manifest.json"))
    (root / "developer").mkdir()
    (root / "developer/comparison.json").write_text(json.dumps([
        {"instance": "fixture-1", "developer_tests": ["tests/test_hidden.py::test_secret"]}]))
    result = audit_experiment(root)
    assert result["status"] == "clean", result["evidence_gaps"]


def test_share_through_repair_and_run_separate_refinements(tmp_path):
    study = WriterMatrix(variants=[A, dict(B, arms=["baseline"])], reuse_common_stages=True)
    results, calls = execute(tmp_path, study, [READY, submit("broken"), submit("fixed"), DONE, DONE])
    assert len(calls) == 5
    assert results["A"]["guided"][0] == results["B"]["baseline"][0]
    assert results["A"]["guided"][0] is not results["B"]["baseline"][0]
    audit(tmp_path)


def test_separate_joint_repair_from_one_screened_submission(tmp_path):
    study = WriterMatrix(variants=[A, dict(label="joint", writer_profile="planned-joint-repair-v1")],
                         reuse_common_stages=True)
    assert study.explain()["joint"] == dict(context="A", plan="A", draft="A", repair="joint")
    results, calls = execute(tmp_path, study, [
        READY, submit("broken"), submit("standard"), DONE, submit("joint"), DONE])
    assert len(calls) == 6
    assert "test_broken" in str(calls[4]["messages"]) and "test_standard" not in str(calls[4]["messages"])
    assert calls[4]["tools"] == calls[0]["tools"] != calls[2]["tools"]
    audit(tmp_path)


def test_direct_and_plan_and_two_independent_groups(tmp_path):
    study = WriterMatrix(variants=[A, C, dict(label="D", writer_profile="direct-v1"),
                                  dict(label="E", writer_profile="direct-draft-v1")],
                         reuse_common_stages=[dict(members=["A", "C"], through="repair"),
                                              dict(members=["D", "E"], through="draft")])
    _, calls = execute(tmp_path, study, [submit("direct"), DONE, READY, submit("c"), DONE, DONE,
                                         submit("a"), DONE], order=["D", "C", "E", "A"])
    assert len(calls) == 8
    audit(tmp_path)


def test_dry_run_profile_equivalence_and_no_rejoining(tmp_path):
    spec = tmp_path / "matrix.toml"
    spec.write_text("""
version = 2
reuse_common_stages = true
[[variants]]
label = "A"
writer_profile = "phased-v1"
[[variants]]
label = "B"
[variants.writer]
profile = "plan-then-write-v1"
design = "contract-pair"
[[variants]]
label = "C"
writer_profile = "contract-pair-v1"
""")
    plan = WriterMatrix.load(spec).explain()
    assert plan["B"] == plan["C"] == dict(context="A", plan="A", draft="B", repair="B")


@pytest.mark.parametrize("changes", [
    {"provider": "other"}, {"calls_per_stage": 4}, {"prompt_profile": "core"},
    {"writer_interventions": (*PLANNED, "dynamic_tools")},
    {"writer_interventions": (*PLANNED, "counterexample_plan")},
    {"writer_interventions": (*PLANNED, "check_test")},
    {"draft_access_context": "routes"}, {"writer_interventions": (*PLANNED, "traced_setup")},
    {"writer_interventions": (*PLANNED, "public_surface")},
])
def test_upstream_change_isolates_all_downstream_model_calls(changes):
    plan = WriterMatrix(variants=[A, dict(B, **changes)], reuse_common_stages=True).explain()
    assert all(plan["B"][stage] == "B" for stage in ("plan", "draft", "repair"))


@pytest.mark.parametrize("bad", [
    [{"members": ["A", "B"], "through": "plan"}, {"members": ["B", "C"], "through": "draft"}],
    [{"members": ["A", "missing"], "through": "plan"}], [{"members": ["A", "A"], "through": "plan"}],
    [{"members": ["A", "B"], "through": "unknown"}], "yes",
])
def test_reject_ambiguous_permissions(bad):
    with pytest.raises(ValueError):
        WriterMatrix(variants=[A, B, C], reuse_common_stages=bad)


def test_no_plan_does_not_reroll_but_independent_control_continues(tmp_path):
    study = WriterMatrix(variants=[A, B, C],
                         reuse_common_stages=[dict(members=["A", "B"], through="repair")])
    histories, calls = execute(tmp_path, study, [submit("premature"), READY, submit("fresh"), DONE])
    assert histories["A"] == histories["B"] == {}
    assert len(calls) == 4 and histories["C"]["guided"]
    assert read(tmp_path / "comparison.json")["branches"]["B"]["status"] == "blocked_by_prefix"


def test_calls_per_stage_includes_inherited_calls(tmp_path):
    study = WriterMatrix(calls_per_stage=4, variants=[A, B],
                         reuse_common_stages=[dict(members=["A", "B"], through="draft")])
    _, calls = execute(tmp_path, study, [
        ("read_source", {"path": "lib.py"}), READY, submit("broken"), submit("broken_again"), DONE,
        submit("broken_other"), DONE])
    assert len(calls) == 7
    path = tmp_path / "variants/B/draft/usage.json"
    assert read(path)["dispatch_count"] == 4 and read(path)["inherited_dispatches"] == 3
    audit(tmp_path)


@pytest.mark.parametrize("target", ["owners", "usage", "accounting", "screen", "history"])
def test_audit_rejects_mismatched_shared_evidence(tmp_path, target):
    from evalium.leakage import audit_experiment

    study = WriterMatrix(variants=[A, B], reuse_common_stages=True)
    execute(tmp_path, study, [READY, submit("one"), DONE, DONE])
    audit(tmp_path)
    root = tmp_path / "variants/B/draft"
    receipt = read(tmp_path / "comparison.json")
    if target == "owners":
        path = tmp_path / "comparison-manifest.json"
        data = read(path)
        data["owners"]["B"]["draft"] = "B"
    elif target == "usage":
        path = root / "usage.json"
        data = read(path)
        data["inherited_dispatches"] = 0
    elif target == "accounting":
        path = tmp_path / "comparison.json"
        data = read(path)
        data["physical_dispatches"] += 1
    elif target == "screen":
        path = root / "screening.json"
        data = read(path)
        data[0]["behavior"] = "another case"
    else:
        cid = receipt["branches"]["B"]["conversation"]
        path = sorted((tmp_path / "variants/A/draft/trajectory" / cid / "events").glob("*.json"))[1]
        data = read(path)
        data["llm_message"]["content"][0]["text"] = "changed"
    path.write_text(json.dumps(data))
    assert audit_experiment(tmp_path)["status"] == "insufficient_evidence"


def test_common_ceiling_and_overrides_validated_before_generation():
    with pytest.raises(ValueError):
        WriterMatrix(calls_per_stage=4, variants=[A, dict(B, calls_per_stage=5)])
    with pytest.raises(ValueError):
        WriterMatrix(variants=[A, dict(B, label="a")])
    with pytest.raises(ValueError):
        WriterMatrix(variants=[A, dict(B, writer_profile="phased-v1")])
    with pytest.raises(ValueError):
        WriterMatrix(variants=[A, dict(B, typo=True)])


def test_two_fresh_runs_do_not_share_a_cache(tmp_path):
    study = WriterMatrix(variants=[A, B], reuse_common_stages=True)
    ids = set()
    for trial in ["first", "second"]:
        case = tmp_path / trial
        case.mkdir()
        _, calls = execute(case, study, [READY, submit(trial), DONE, DONE])
        assert len(calls) == 4
        ids.add(read(case / "comparison.json")["branches"]["A"]["conversation"])
    assert len(ids) == 2


def test_profile_plus_explicit_delta_resolves_before_grouping():
    custom = dict(A, label="custom", enable_flags=["contract_pair"])
    study = WriterMatrix(variants=[A, custom, C], reuse_common_stages=True)
    assert study.explain()["C"] == dict(context="A", plan="A", draft="custom", repair="custom")
    restored = dict(C, disable_flags=["contract_pair"])
    assert WriterMatrix(variants=[A, restored], reuse_common_stages=True).explain()["C"]["repair"] == "A"
    for change in (dict(enable_flags=["joint_repair"]), dict(disable_flags=["phase_only"]),
                   dict(enable_flags=["phased_draft"]), dict(disable_flags=["failure_repair"])):
        with pytest.raises(ValueError):
            WriterMatrix(variants=[A, dict(C, **change)])


def test_same_profile_different_planning_prompts_start_new_sessions(tmp_path):
    changed = dict(A, label="challenge", enable_flags=["counterexample_plan"])
    study = WriterMatrix(variants=[A, changed], reuse_common_stages=True)
    _, calls = execute(tmp_path, study, [
        READY, submit("first"), DONE, READY, submit("second"), DONE])
    assert len(calls) == 6 and calls[0]["messages"] != calls[3]["messages"]
    assert "test_first" not in str(calls[3]["messages"])
    audit(tmp_path)


def test_timeout_after_fork_does_not_consume_sibling_budget(tmp_path, monkeypatch):
    from openhands.sdk.llm.exceptions import LLMTimeoutError
    from evalium.generation.pipeline import handoff

    study = WriterMatrix(variants=[A, C], calls_per_stage=4, reuse_common_stages=True)
    submit_from_plan = handoff.submit_from_plan

    def interrupt_a(source, status, flags, *args):
        if "contract_pair" not in flags:
            source.agent.llm._dispatches.append(42)
            raise LLMTimeoutError("fixture")
        return submit_from_plan(source, status, flags, *args)

    monkeypatch.setattr(handoff, "submit_from_plan", interrupt_a)
    histories, _ = execute(tmp_path, study, [READY, submit("other"), DONE])
    receipt = read(tmp_path / "comparison.json")
    assert receipt["branches"]["A"]["status"] == "model_timeout"
    assert receipt["branches"]["C"]["stages"]["draft"]["inherited"] == 1
    assert histories["A"] == {} and histories["C"]["guided"]
    assert receipt["physical_dispatches"] == 4


def test_reject_unbound_provider_and_unsafe_reuse_before_dispatch(tmp_path):
    from evalium.agent import generate_design_comparison

    study = WriterMatrix(variants=[A, dict(B, provider="second")], reuse_common_stages=True)
    with pytest.raises(ValueError, match="Unbound"):
        generate_design_comparison(None, {}, tmp_path, manifest=study)
    assert not list(tmp_path.iterdir())
    (tmp_path / "variants").mkdir()
    with pytest.raises(FileExistsError):
        generate_design_comparison(None, dict(default=None, second=None), tmp_path, manifest=study)
