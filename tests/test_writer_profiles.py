"""Pin new shorthand to the same experiment identity as the original settings."""
import json
from pathlib import Path
import tomllib

import pytest

from evalium.cli import build_parser, run_command
from evalium.config.profiles import describe_interventions
from evalium.experiment.manifest import Experiment, load_experiment
from evalium.generation.repair.policy import RepairPolicy, RuntimeRepair


EXAMPLES = Path(__file__).resolve().parents[1] / "examples/profiles"
K = ["draft_quality", "recover_submissions", "api_contracts", "single_submission",
     "failure_repair", "iterative_repair", "progress_repair", "deduplicate_submissions",
     "final_submission", "phased_draft"]
BASE = """version = 1
instances = ["example__repo-1"]
models = [{label="offline", model="offline", budget_usd=1.0}]
"""


@pytest.mark.parametrize("profile,extra", [
    ("plan-then-write-v1", []),
    ("primary-case-first-v1", ["input_partition", "oracle_selection", "primary_case_first"]),
    ("contract-pair-v1", ["contract_pair"]),
    ("planned-joint-repair-v1", ["observable_repair", "joint_repair", "stable_repair"]),
])
def test_profile_and_raw_flags_have_identical_frozen_manifest(tmp_path, profile, extra):
    path = tmp_path / "study.toml"
    path.write_text(BASE + f'writer_profile = "{profile}"')
    named = load_experiment(path)
    path.write_text(BASE + """refinement_protocol = "matched"
draft_access_context = "grounded_v3"
feedback_policy = "structured"
contrast = "off"
judge = false
calls_per_stage = 6
""" + "writer_interventions = " + json.dumps(K + extra))
    assert named == load_experiment(path)
    assert describe_interventions(named[0].writer_interventions)["recipe"] == profile
    assert named[2]["prompts"]["stable_tools"]
    assert "writer_profile" not in named[2] and "writer" not in named[2]


@pytest.mark.parametrize("repair", ["progress", "observable", "joint", "adaptive-joint", "branch"])
@pytest.mark.parametrize("design", ["standard", "primary-case-first", "contract-pair", "counterexample-plan",
                                    "oracle", "input", "combined", "oracle-design"])
@pytest.mark.parametrize("catalog", ["stable", "dynamic", "stable-through-repair"])
def test_stage_choices_round_trip(repair, design, catalog):
    stages = dict(repair=repair, design=design, tool_catalog=catalog)
    raw = dict(tomllib.loads(BASE), writer=dict(profile="plan-then-write-v1", **stages))
    plan = Experiment.model_validate(raw)
    summary = describe_interventions(plan.writer_interventions)
    assert {k: summary[k] for k in stages} == stages
    assert "writer_interventions" not in raw
    assert ("joint_repair" in plan.writer_interventions) == (repair in {"joint", "adaptive-joint", "branch"})
    runtime = RuntimeRepair.from_flags(plan.writer_interventions)
    legacy = RepairPolicy.from_flags(plan.writer_interventions)
    assert runtime.strategy.value == repair
    for option in (*vars(legacy), "fixed_joint"):
        assert getattr(runtime, option) == getattr(legacy, option)


@pytest.mark.parametrize("bad", [
    'writer_profile="phased-v1"\nwriter_interventions=[]',
    'writer_profile="phased-v1"\njudge=true',
    'writer_profile="phased-v1"\ncalls_per_stage=3',
    'writer_profile="phased-v1"\n[writer]\nprofile="phased-v1"',
    'writer_profile="phased-v1"\nevidence_router="extra"',
    '[writer]\nprofile="phased-v1"\ndesign="K+"',
    '[writer]\nprofile="phased-v1"\nrepar="joint"',
    '[writer]\nprofile="phased-v1"\nrepair=true',
])
def test_ambiguous_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        Experiment.model_validate(tomllib.loads(BASE + bad))


def test_direct_keeps_final_submission_and_progress_without_phasing():
    plan = Experiment.model_validate(dict(tomllib.loads(BASE), writer_profile="direct-draft-v1"))
    assert plan.writer_interventions == K[:-1]
    assert plan.calls_per_stage == 6
    assert describe_interventions(plan.writer_interventions)["recipe"] == "direct-draft-v1"


@pytest.mark.parametrize("old,current", [
    ("direct-v1", "direct-draft-v1"),
    ("phased-v1", "plan-then-write-v1"),
    ("primary-first-v1", "primary-case-first-v1"),
    ("phased-joint-v1", "planned-joint-repair-v1"),
    ("fixed-joint-v1", "direct-joint-repair-v1"),
])
def test_historical_names_preserve_full_manifest(tmp_path, old, current):
    path = tmp_path / "study.toml"
    path.write_text(BASE + f'writer_profile = "{old}"')
    original = load_experiment(path)
    path.write_text(BASE + f'writer_profile = "{current}"')
    assert load_experiment(path) == original
    assert describe_interventions(original[0].writer_interventions)["recipe"] == current


def test_original_custom_profile_remains_valid():
    settings = tomllib.loads(BASE)
    old = dict(profile="phased-v1", design="contract-pair")
    assert Experiment.model_validate(dict(settings, writer=old)) == Experiment.model_validate(
        dict(settings, writer_profile="contract-pair-v1"))


@pytest.mark.parametrize("file,recipe", [
    ("plan-then-write.toml", "plan-then-write-v1"),
    ("design/contract-pair.toml", "contract-pair-v1"),
    ("design/primary-case-first.toml", "primary-case-first-v1"),
])
def test_explain_examples_is_read_only(file, recipe, capsys):
    parser = build_parser()
    args = ["experiment", str(EXAMPLES / file), "--explain"]
    assert run_command(parser.parse_args(args), parser) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["writer"]["recipe"] == recipe
    assert summary["arms"] == ["baseline", "guided"]
    assert summary["planning"]["investigation_calls_within_draft"] == 4
    assert summary["draft_calls_including_repair"] == summary["refinement_calls_per_arm"] == 6
    assert summary["post_freeze"]["panels"] == summary["instances"]
    with pytest.raises(SystemExit):
        parser.parse_args([*args, "--execute"])
