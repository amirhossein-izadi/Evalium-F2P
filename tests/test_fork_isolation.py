import json

import pytest
from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.llm.exceptions import LLMServiceUnavailableError, LLMTimeoutError

from evalium import agent
from evalium.artifacts import write_json
from evalium.benchmark import score_forks
from evalium.case import sha
from evalium.cohort import recovery_record


@pytest.mark.parametrize("failed,wrapped", [("baseline", True), ("guided", False), ("judge", False)])
@pytest.mark.parametrize("error,status", [(LLMTimeoutError, "model_timeout"),
                                          (LLMServiceUnavailableError, "provider_unavailable")])
def test_outage_spends_only_one_fork_and_keeps_the_others(tmp_path, monkeypatch, failed, wrapped, error, status):
    arms = ["baseline", "guided", "judge"]
    (tmp_path / "draft").mkdir()
    write_json(tmp_path / "draft/usage.json", {"calls": [], "estimated_cost_usd_without_cache_discount": 0})
    calls = []

    def refine(source, sandbox, provider, stage, arm, *args):
        calls.append(arm)
        stage.mkdir()
        write_json(stage / "usage.json", {"dispatch_count": 1})
        if arm == failed:
            err = error("do not serialize provider payloads")
            raise ConversationRunError("id", err) if wrapped else err
        write_json(stage / "protocol.json", {"uncovered_changed_lines_shown": []})
        (stage / "candidate-1.py").write_bytes(b"test")
        return [{"sha256": sha(b"test"), "artifact": "candidate-1.py", "behavioral_candidate": True,
                 "behavior": "public assertion", "observations": []}]

    monkeypatch.setattr(agent, "refine_arm", refine)
    monkeypatch.setattr("evalium.generation.final_selection.final_score", lambda *a, **k: {
        "behavioral_candidate": True, "p2p": {"passed": True}, "changed_coverage": {},
        "raw_flip": True, "stable_flip": True, "observations": [], "assertion_audit": {}})
    monkeypatch.setattr("evalium.generation.selection.target_recovery", lambda *a: {})
    histories = agent._refine_independently(arms, None, None, None, tmp_path, None, None)
    assert calls == arms
    assert json.loads((tmp_path / failed / "arm-error.json").read_bytes()) == {
        "arm": failed, "status": status, "dispatch_count": 1}
    rows = score_forks(None, "fixture", tmp_path, {"instance": tmp_path.name}, arms, histories,
                       matched=True, contrast=False, refinement_protocol="matched")
    assert [r["status"] for r in rows] == [status if a == failed else "evaluated" for a in arms]
    write_json(tmp_path / "result.json", {"instance": tmp_path.name, "phase": "paired_generation",
                                         "dataset_revision": "a", "model_dispatch": "started"})
    result = recovery_record(tmp_path, arms)
    assert result["status"] == "partial_generation"
    assert result["solved_by_arm"] == {arm: arm != failed for arm in arms}


def test_other_conversation_errors_still_fail_closed(tmp_path, monkeypatch):
    def fail(*args):
        raise ConversationRunError("id", ValueError("invalid input"))

    monkeypatch.setattr(agent, "refine_arm", fail)
    with pytest.raises(ConversationRunError):
        agent._refine_independently(["judge"], None, None, None, tmp_path, None, None)


def test_auto_single_tool_does_not_expose_extra_tools_or_change_normal_calls():
    from evalium.generation.request_policy import restrict_chat_tools, DispatchLimitError

    tools = [{"function": {"name": name}} for name in ("submit_test", "read_source", "record_review")]
    for name in ("submit_test", "record_review"):
        request = {"tools": tools, "tool_choice": {"type": "function", "function": {"name": name}}}
        restrict_chat_tools(request, base_url="stub", model="m", submit_only=name == "submit_test",
                            single_tool_choice="auto")
        assert request == {"tools": [{"function": {"name": name}}], "tool_choice": "auto"}
    request = {"tools": tools, "tool_choice": "auto"}
    restrict_chat_tools(request, base_url="stub", model="m", submit_only=False, single_tool_choice="auto")
    assert request["tools"] == tools
    with pytest.raises(DispatchLimitError, match="named_tool_missing"):
        restrict_chat_tools({"tools": tools, "tool_choice": {"function": {"name": "unknown"}}},
                            base_url="stub", model="m", submit_only=False, single_tool_choice="auto")


def test_outage_ledger_must_belong_to_this_fork(tmp_path):
    from evalium.generation.diagnostics import interrupted_fork

    stage = tmp_path / "guided"
    stage.mkdir()
    write_json(stage / "usage.json", {"dispatch_count": 1, "dispatch_limit": 3})
    for arm, count in (("baseline", 1), ("guided", 2), ("guided", True)):
        write_json(stage / "arm-error.json", {"arm": arm, "status": "provider_unavailable",
                                               "dispatch_count": count})
        with pytest.raises(ValueError, match="Inconsistent"):
            interrupted_fork(stage)
