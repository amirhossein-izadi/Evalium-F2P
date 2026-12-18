"""Protect the public imports and keep review-only evidence after freeze."""
import ast
from hashlib import sha256
from pathlib import Path

import evalium


def test_historical_research_entry_points():
    from evalium import study, review, semantic_judge
    from evalium.discrimination import replay
    from evalium.failure_paths import production_frames, exception_identity

    assert all(callable(entry) for entry in (
        study.freeze, study.read_frozen, study.compare_instance, review.read_ballot,
        review.test_excerpt, review.score_reviews, semantic_judge.parse_rating,
        semantic_judge.parse_checklist, semantic_judge.blind_payload, replay.feedback_edit_keys,
        replay.shared_feedback_edit, production_frames, exception_identity,
    ))


def test_freeze_uses_no_developer_comparison_or_judging():
    from evalium.study import freeze, read_frozen
    from evalium.research import freeze as module

    assert (freeze, read_frozen) == (module.freeze, module.read_frozen)
    tree = ast.parse(Path(module.__file__).read_text())
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imports <= {"pathlib", "repository.case", "artifacts", "orchestration.verified"}


def test_worker_exception_helpers_have_no_host_dependencies():
    path = Path(evalium.__file__).parent / "worker/exception_context.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module in {"pathlib", "hashlib", "itertools"}
        elif isinstance(node, ast.Import):
            assert {alias.name for alias in node.names} <= {"builtins", "os", "re", "traceback"}


def test_judging_code_is_pinned_separately_from_generation():
    from evalium.generation.prompts import prompt_manifest

    root = Path(evalium.__file__).parent
    writer = prompt_manifest("testing", "matched", writer_interventions=["draft_quality"])
    reviewed = prompt_manifest("testing", "matched", writer_interventions=["draft_quality"], semantic_judge=True)
    assert "review_protocol_sha256" not in writer
    assert writer["pipeline_sha256"] == reviewed["pipeline_sha256"]
    worker = "worker/exception_context.py"
    assert writer["draft_quality_sha256"][worker] == sha256((root / worker).read_bytes()).hexdigest()
    for path in ("freeze.py", "review/ballots.py", "review/excerpts.py", "review/judge_responses.py", "review/scoring.py"):
        key = "research/" + path
        assert reviewed["review_protocol_sha256"][key] == sha256((root / key).read_bytes()).hexdigest()
