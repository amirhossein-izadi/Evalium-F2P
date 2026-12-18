"""Public behavior at the boundaries between configuration, writing and scoring."""
from unittest.mock import patch

import pytest

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.generation.tools.submission import CandidateReviewer


@pytest.mark.parametrize("flags,benchmark_error,agent_error", [
    (["progress_repair", "branch_repair"],
     "progress_repair requires iterative_repair",
     "branch_repair requires adaptive_joint_repair"),
    (["api_contracts", "iterative_repair"],
     "iterative_repair requires failure_repair",
     "iterative_repair requires failure_repair"),
    (["single_submission", "setup_probe"],
     "single_submission requires recover_submissions",
     "setup_probe requires iterative_repair"),
])
def test_validation_order_before_any_output(tmp_path, flags, benchmark_error, agent_error):
    with pytest.raises(ValueError) as benchmark:
        generation_arms(writer_interventions=flags)
    with pytest.raises(ValueError) as agent:
        generate_pair(None, None, tmp_path, writer_interventions=flags)
    assert str(benchmark.value) == benchmark_error
    assert str(agent.value) == agent_error
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("enabled", [False, True])
def test_api_diagnostic_changes_feedback_only(tmp_path, enabled):
    score = {
        "observations": [{"revision": "base", "status": "error", "exception": "TypeError"},
                         {"revision": "head", "status": "passed"}] * 2,
        "behavioral_candidate": False, "stable_flip": True,
        "api_failure_evidence": {"path": "pkg/api.py"},
    }

    class StopBeforeDispatch(Exception):
        pass

    def inspect(sandbox, provider, directory, reviewer, **kwargs):
        control = CandidateReviewer(None, directory, guided=False)
        expected = control.feedback(score)
        assert "api_failure_evidence" not in expected
        if enabled:
            expected["api_failure_evidence"] = score["api_failure_evidence"]
        assert reviewer.feedback(score) == expected
        assert not expected["behavioral_candidate"]
        assert expected["screening_verdict"] == "unattributed_failure"
        raise StopBeforeDispatch

    with patch("evalium.agent.create_conversation", inspect), pytest.raises(StopBeforeDispatch):
        generate_pair(None, None, tmp_path, writer_interventions=["api_change_diagnostics"] if enabled else [])


def test_legacy_imports_and_new_code_fingerprints():
    from hashlib import sha256
    from pathlib import Path

    import evalium
    from evalium.config.arms import generation_arms as configured_arms
    from evalium.config.writer import WriterIntervention
    from evalium.generation.interventions import WriterIntervention as LegacyOptions
    from evalium.generation.prompts import prompt_manifest

    assert configured_arms is generation_arms
    assert WriterIntervention is LegacyOptions
    flags = ["draft_quality", "failure_repair", "iterative_repair", "phased_draft", "contract_pair", "scoped_oracle"]
    manifest = prompt_manifest("testing", "matched", writer_interventions=flags)
    pins = {**manifest["pipeline_sha256"], **manifest["handoff_sha256"], **manifest["draft_quality_sha256"]}
    root = Path(evalium.__file__).parent
    for name in ("config/arms.py", "config/writer.py", "config/dependencies.py",
                 "generation/pipeline/anchor.py", "generation/pipeline/plan.py", "generation/pipeline/draft.py",
                 "generation/pipeline/submission.py", "generation/revision/context.py", "generation/revision/review.py",
                 "generation/revision/routing.py", "generation/prompts/catalog.py", "generation/prompts/provenance.py",
                 "generation/repair/hints.py", "generation/repair/policy.py", "generation/design/oracle_scope.py"):
        assert pins[name] == sha256((root / name).read_bytes()).hexdigest()


def test_repair_policy_maps_all_legacy_switches_independently():
    from dataclasses import asdict
    from typing import get_args
    from evalium.config.writer import WriterIntervention
    from evalium.generation.repair.policy import RepairPolicy

    names = {"iterative": "iterative_repair", "progress": "progress_repair",
             "teardown": "restore_teardown", "prerequisites": "prerequisite_checks"}
    flags = get_args(WriterIntervention)
    for key in asdict(RepairPolicy()):
        option = names.get(key, key)
        assert option in flags
        assert [k for k, v in asdict(RepairPolicy.from_flags([option])).items() if v] == [key]


@pytest.mark.parametrize("budget,expected", [(1, "budget_spent"), (2, "requested")])
def test_revision_continuation_uses_the_current_fork_and_remaining_budget(tmp_path, budget, expected):
    import json
    from unittest.mock import Mock
    from evalium.generation.refinement import RefinementSettings, SharedDraft, refine_arm

    source = Mock()
    branch = source.fork.return_value
    branch.id.hex = "fork"
    writer = branch.agent.llm
    writer._dispatches = []
    anchor = {"artifact": "candidate-1.py", "sha256": "first", "behavioral_candidate": True}
    targets = {"lines": {"targets": [4]}, "branches": {"targets": []}}
    draft = SharedDraft(anchor, anchor["artifact"], b"source", targets,
                        {"writer_interventions": ["paired_refinement", "final_submission"]}, None, [])
    settings = RefinementSettings("matched", "condition", budget, False, None, None)

    def revise(conversation):
        assert conversation is branch
        writer._dispatches.append(1)
        reviewer = branch.agent._candidate_reviewer
        reviewer.attempts.append({**anchor, "sha256": f"revision-{len(writer._dispatches)}"})
        return True

    stage = tmp_path / "guided_assertions"
    with patch("evalium.generation.refinement.run_turn", side_effect=revise), \
            patch("evalium.generation.refinement.save_usage") as save:
        refine_arm(source, None, None, stage, stage.name, draft, settings)
    record = json.loads((stage / "protocol.json").read_bytes())
    assert record["continuation"]["status"] == expected
    assert len(writer._dispatches) == branch.send_message.call_count == budget
    assert branch.send_message.call_args_list[0].args == (record["revision_prompt"],)
    if expected == "requested":
        assert branch.send_message.call_args.args == (record["continuation"]["prompt"],)
        assert record["continuation"]["revision_sha256"] == "revision-1"
    save.assert_called_once_with(branch, None, stage)
    branch.close.assert_called_once()
