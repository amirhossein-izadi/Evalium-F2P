"""Instability may justify a writer turn. Only a fresh stable test can earn credit."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evalium.case import sha
from evalium.evaluation import screening_verdict
from evalium.generation.failure_repair import repair_evidence
from evalium.generation.repair_loop import repair_loop
from evalium.leakage.repair_loop import verify_iterations
from evalium.sandbox import reference_verdict


def variable():
    messages = [dict(test="case", revision="base", status="assertion_failure", test_line=3,
                     in_test_body=True, exception_type="builtins.AssertionError", exception="AssertionError",
                     assertion_operands={"left_type": "builtins.int", "right_type": "builtins.int"},
                     failure_fingerprint=sha(value.encode()), detail=value)
                for value in ("private-13", "private-15")]
    return messages + [dict(revision="head", test="case", status="passed") for _ in range(2)]


@pytest.mark.parametrize("index,delta", [
    (0, {"in_test_body": False}), (1, {"test_line": 4}), (1, {"test": "another"}),
    (0, {"assertion_operands": None}), (1, {"failure_fingerprint": ""}),
    (0, {"subtest_failure_digest": "abc"}), (0, {"exception_type": "custom.AssertionError"}),
    (2, {"status": "timeout"}), (3, {"test": "another"}), (1, {"status": "passed"}),
    (0, {"causal_product_exception": "error"}), (1, {"failure_fingerprint": sha(b"private-13")}),
])
def test_a_label_cannot_override_inconsistent_or_incomplete_evidence(index, delta):
    score = reference_verdict(variable(), None)
    score["observations"][index].update(delta)
    assert (repair_evidence(score, fixed_joint=True) or {}).get("kind") != "variable_assertion"


@pytest.mark.parametrize("limit", [2, 3])
def test_variable_failure_can_use_remaining_turn_without_displacing_checkpoint(tmp_path, limit):
    import json

    score = reference_verdict(variable(), None)
    assert screening_verdict(score) == "inconsistent_replays"
    assert not score["behavioral_candidate"] and repair_evidence(score) is None
    prior = reference_verdict([dict(revision=r["revision"], test="case", status="passed")
                               for r in variable()], None)
    for i, row in enumerate((prior, score)):
        data = f"class T:\n    def test_case(self):\n        self.assertEqual(api({i}), expected)"
        row.update(artifact=f"{i}.py", sha256=sha(data.encode()))
        (tmp_path / row["artifact"]).write_text(data)
    reviewer = SimpleNamespace(output=tmp_path, attempts=[prior], sandbox=None)
    llm = SimpleNamespace(_dispatches=[1], _call_limit=limit)
    chat = SimpleNamespace(agent=SimpleNamespace(llm=llm, _sdk_turns=[dict(start_event_index=3, event_count=0)]),
                           state=SimpleNamespace(events=[]))

    def send(_, __, prompt):
        llm._dispatches.append(len(llm._dispatches) + 1)
        chat.state.events.append({"llm_message": {"role": "user", "content": [{"text": prompt}]}})
        if len(llm._dispatches) == 2:
            score["behavior"] = "preserve the result"
            reviewer.attempts.append(score)
            chat.state.events.append({"kind": "ActionEvent", "tool_name": "submit_test",
                                      "action": {"source": data, "behavior": score["behavior"]}})
        else:
            assert "private-" not in prompt and "full comparison" in prompt
            assert "discarded edit" not in prompt

    with patch("evalium.generation.repair_loop._retry_once", send), \
            patch("evalium.generation.repair_loop.route_evidence", return_value={"status": "unknown"}):
        selected, _ = repair_loop(chat, reviewer, prior, mechanical=False, prerequisites=False,
                                  api_contracts=False, progress=True, joint_repair=True, observable_repair=True)
    record = json.loads((tmp_path / "draft-quality.json").read_bytes())
    assert selected is prior and record["extra_dispatches"] == limit - 1
    assert record["stop"] == ("budget_exhausted" if limit == 2 else "no_new_submission")
    assert screening_verdict(score) == "inconsistent_replays"
    turns = [{}, dict(conversation_id="chat", start_event_index=1, event_count=1),
             dict(conversation_id="chat", start_event_index=3, event_count=0)]
    usage = dict(dispatch_limit=limit, dispatch_count=limit, sdk_turns=turns[:limit])
    args = (record, [prior, score], prior, usage, limit, {"chat": chat.state.events})
    opts = dict(stage=tmp_path, progress=True, prerequisites=False, observable_repair=True, joint_repair=True)
    assert verify_iterations(*args, **opts) is prior
    if limit == 3:
        step = record["steps"][1]
        assert step["progress"]["restore"] is False and step["progress"]["runnable"] == prior["sha256"]
        step["evidence"]["test_line"] += 1
        with pytest.raises(ValueError, match="invalid repair input"):
            verify_iterations(*args, **opts)


def test_same_site_failure_on_both_revisions_is_a_different_repair():
    from evalium.generation.repair_loop import repair_prompt

    rows = variable()[:2]
    for row in rows:
        row.pop("assertion_operands")  # Unary assertions have no operand pair.
    score = reference_verdict(rows + [dict(r, revision="head") for r in rows], None)
    assert repair_evidence(score) is None
    evidence = repair_evidence(score, fixed_joint=True)
    assert evidence["verdict"] == "fails_on_fixed_revision" and evidence["revision"] == "head"
    prompt = repair_prompt({"evidence": evidence, "progress": {"recent_outcomes": ["variable_assertion"]}})
    assert "Both revisions failed" in prompt and "passed twice" not in prompt and "private-" not in prompt
    score["observations"][-1]["test_line"] += 1
    assert repair_evidence(score, fixed_joint=True) is None
