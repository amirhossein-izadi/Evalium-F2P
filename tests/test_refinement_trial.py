"""Budget and information boundaries for the optional paired trial."""

import pytest

from evalium.benchmark import generation_arms
from evalium.generation.prompts.rendering import assertion_guidance, prompt_manifest
from evalium.generation.refinement_trial import continuation, validate_trial

FLAGS = ("paired_refinement",)


def step(arm="guided_refresh", *, used=1, completed=True, attempts=None):
    if attempts is None:
        observation = {
            "revision": "head", "status": "passed",
            "test_body_changed_lines": {"app.py": {"eligible": [7, 8], "hit": [7]}},
            "test_body_changed_branches": {"app.py": {"eligible": [[8, 9]], "hit": []}},
        }
        attempts = [{"sha256": "a"}, {"sha256": "b", "behavioral_candidate": True,
                                      "observations": [observation, observation]}]
    return continuation(arm, attempts, completed=completed, used=used, ceiling=3, final_submission=True)


def test_refresh_only_uses_latest_stable_test_body():
    current = step(used=2)
    assert current["lines"] == [{"file": "app.py", "line": 8}]
    assert current["branches"] == [{"file": "app.py", "from": 8, "to": 9}]
    assert current["revision_sha256"] == "b"
    assert current["remaining"] == 1
    assert "app.py" in current["prompt"]
    assert step("baseline") == step("guided")
    assert "app.py" not in step("guided")["prompt"]
    assert step("guided_assertions")["prompt"] == step("guided")["prompt"].replace(
        "Remaining writer", assertion_guidance() + "\nRemaining writer"
    )


def test_no_invented_gaps():
    failed = step(attempts=[{"sha256": "a"}, {"sha256": "b", "behavioral_candidate": False,
                                               "observations": []}])
    assert failed["basis"] == dict(lines="draft_unavailable", branches="draft_unavailable")
    assert failed["lines"] == failed["branches"] == []


def test_no_retry_after_finish_duplicate_or_exhaustion():
    assert step(completed=False)["status"] == "turn_stopped"
    assert step(used=3)["status"] == "budget_spent"
    assert step(attempts=[{}])["status"] == "no_single_revision"
    assert step(attempts=[{"sha256": "x"}] * 2)["status"] == "duplicate"


def test_trial_is_pinned_and_opt_in():
    arms = generation_arms(refinement_protocol="matched", writer_interventions=FLAGS)
    assert arms == ["baseline", "guided", "guided_refresh", "guided_assertions"]
    assert generation_arms(refinement_protocol="matched") == arms[:2]
    validate_trial(FLAGS, "matched", arms[::-1])
    with pytest.raises(ValueError):
        validate_trial((), "matched", arms)
    for extra in [("coverage_context",), ("paired_focus",), ("focused_refinement",)]:
        with pytest.raises(ValueError):
            generation_arms(refinement_protocol="matched", writer_interventions=FLAGS + extra)
    manifest = prompt_manifest("testing", "matched", writer_interventions=FLAGS)
    assert "strengthen_assertions.md" in manifest["asset_sha256"]
    assert "refinement_trial.py" in manifest["refinement_trial_sha256"]
    assert "refinement_trial_sha256" not in prompt_manifest("testing", "matched")


def test_continuation_is_bound_to_actual_prompt_and_dispatches():
    from evalium.leakage.refinement_trial import verify_continuation

    attempts = [{"sha256": "a"}, {"sha256": "b"}]
    record = step("guided", attempts=attempts)
    protocol = {"continuation": record, "revision_prompt": "start", "revision_conversation": "c",
                "writer_interventions": [*FLAGS, "final_submission"]}
    usage = {"dispatch_count": 2, "dispatch_limit": 3, "sdk_turns": [
        {"conversation_id": "c", "start_event_index": start} for start in (1, 3)
    ]}
    traces = {"c": [{"llm_message": {"role": "user", "content": [{"text": prompt}]}}
                    for prompt in ("start", "tool feedback", record["prompt"])]}
    verify_continuation("guided", protocol, usage, attempts, traces)
    with pytest.raises(ValueError, match="budget"):
        verify_continuation("guided", protocol, dict(usage, dispatch_count=1), attempts, traces)
    with pytest.raises(ValueError, match="decision"):
        verify_continuation("guided_assertions", protocol, usage, attempts, traces)
    traces["c"][-1]["llm_message"]["content"][0]["text"] += " untracked"
    with pytest.raises(ValueError, match="prompt"):
        verify_continuation("guided", protocol, usage, attempts, traces)
