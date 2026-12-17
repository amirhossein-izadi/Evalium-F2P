import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.case import sha
from evalium.generation.final_selection import relaunch_incumbent
from evalium.generation.tools.submission import CandidateReviewer, SubmitTest
from evalium.leakage.inventory import _preview_event_ids, _verify_previews, _verify_trace
from evalium.provider import Provider
from evalium.sandbox import Sandbox, reference_verdict


def _observations(repeats):
    replay = [
        {"revision": "base", "status": "assertion_failure", "exception": "AssertionError",
         "in_test_body": True, "test_line": 5, "detail": "AssertionError: wrong value"},
        {"revision": "head", "status": "passed",
         "changed_lines": {"feature.py": {"eligible": [2, 3], "hit": [2]}}},
    ]
    return [dict(ob) for _ in range(repeats) for ob in replay]


def test_legacy_feedback_discloses_the_omitted_detail_prefix(tmp_path):
    raw = _observations(2)
    for item in raw:
        if item["revision"] == "base":
            item["detail"] = "prefix" + "x" * 900
    reviewer = CandidateReviewer(Mock(), tmp_path, guided=False)
    feedback = reviewer.feedback(reference_verdict(raw, None))
    assert feedback["first_base_detail"] == "x" * 900
    assert feedback["first_base_detail_omitted_chars"] == 6
    assert "first_head_detail_omitted_chars" not in feedback


def test_preview_is_not_screening_and_retries_infrastructure_failures(tmp_path):
    raw = _observations(1)
    initial = [{**raw[0], "status": "runner_error"}, raw[1]]
    sandbox = Mock()
    sandbox.verify.side_effect = [
        reference_verdict(initial, None), reference_verdict(raw, None), reference_verdict(_observations(2), None),
    ]
    reviewer = CandidateReviewer(sandbox, tmp_path, guided=False, adaptive_writer=True)
    submission = SubmitTest(source="def test_case(): pass", behavior="Issue behavior reproduced.")
    initial[0]["detail"] = "Internal transient failure details"
    first = json.loads(reviewer.preview(submission.source).payload)
    second = json.loads(reviewer.preview(submission.source).payload)
    assert first["screening_verdict"] == "infrastructure_failure"
    assert "first_base_detail" not in first
    assert second["screening_verdict"] == "observed_flip_requires_replays"
    assert "writer_triage" not in second
    assert "behavioral_candidate" not in second
    assert json.loads(reviewer.preview(submission.source).payload) == second
    assert len(json.loads((tmp_path / "previews.json").read_text())) == 2
    assert reviewer.attempts == []
    assert not (tmp_path / "screening.json").exists()
    reviewer(submission)
    assert reviewer.attempts[0]["behavioral_candidate"]
    assert sandbox.verify.call_args_list == [
        call(submission.source.encode(), repeats=1),
        call(submission.source.encode(), repeats=1),
        call(submission.source.encode(), repeats=2),
    ]


def test_preview_audit_binds_every_execution_without_counting_cache_hits(tmp_path):
    valid = _observations(1)
    transient = [{**valid[0], "status": "runner_error"}, valid[1]]
    sandbox = Mock()
    sandbox.verify.side_effect = [
        reference_verdict(transient, None), reference_verdict(valid, None), reference_verdict(valid, None),
    ]
    reviewer = CandidateReviewer(sandbox, tmp_path, guided=False)
    events = []
    for i, source in enumerate(("same", "same", "same", "other", "other")):
        feedback = reviewer.preview(source)
        events += [
            {"id": str(i), "kind": "ActionEvent", "tool_name": "check_test",
             "tool_call_id": f"call-{i}", "action": {"source": source}},
            {"id": f"response-{i}", "kind": "ObservationEvent", "tool_name": "check_test", "action_id": str(i),
             "tool_call_id": f"call-{i}", "observation": {"payload": feedback.payload, "is_error": False}},
        ]
    trace = {"draft": events}
    turn = {"conversation_id": "draft", "start_event_index": 0, "event_count": len(events),
            "tool_actions": {"check_test": 5}}
    ledger_path = tmp_path / "previews.json"
    ledger = json.loads(ledger_path.read_text())
    assert len(ledger) == sandbox.verify.call_count == 3
    _verify_previews(tmp_path, [turn], trace)

    ledger_path.write_text(json.dumps(ledger[:1]))
    with pytest.raises(ValueError, match="missing execution"):
        _verify_previews(tmp_path, [turn], trace)

    wrong_observations = deepcopy(ledger)
    wrong_observations[1]["observations"][0]["status"] = "passed"
    ledger_path.write_text(json.dumps(wrong_observations))
    with pytest.raises(ValueError, match="inconsistent preview entry"):
        _verify_previews(tmp_path, [turn], trace)

    wrong_verdict = {**ledger[-1]["feedback"], "screening_verdict": "passes_on_both"}
    ledger[-1]["feedback"] = wrong_verdict
    ledger_path.write_text(json.dumps(ledger))
    for event in events[-4:]:
        if event["kind"] == "ObservationEvent":
            event["observation"]["payload"] = json.dumps(wrong_verdict)
    with pytest.raises(ValueError, match="verdict disagrees"):
        _verify_previews(tmp_path, [turn], trace)

    ledger_path.unlink()
    with pytest.raises(ValueError, match="action count"):
        _verify_previews(tmp_path, [{**turn, "tool_actions": {}}], trace)
    with pytest.raises(ValueError, match="missing observations"):
        _verify_previews(tmp_path, [{**turn, "event_count": len(events) - 1}], {"draft": events[:-1]})
    with pytest.raises(ValueError, match="omit preview events"):
        _verify_previews(tmp_path, [{**turn, "start_event_index": len(events), "event_count": 0,
                                    "tool_actions": {}}], trace)


def _request_response(requests):
    def respond(**request):
        requests.append(request)
        seq = len(requests)
        steps = [
            ("read_source", {"path": "feature.py"}),
            ("check_test", {"source": "frozen draft bytes"}),
            ("submit_test", {"source": "frozen draft bytes", "behavior": "Behavior from the issue."}),
        ]
        name, args = steps[seq - 1] if seq <= len(steps) else ("finish", {"message": "Keep the draft."})
        message = {"role": "assistant", "tool_calls": [{
            "id": f"call-{seq}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}],
                             usage={"prompt_tokens": 20, "completion_tokens": 5})
    return respond


def test_focused_context_and_preview_through_openhands(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    for root in (base, head):
        root.mkdir()
        (root / "feature.py").write_text("# ONLY_IN_DRAFT_TOOL_HISTORY\n")
    case = SimpleNamespace(
        base=base, head=head, patch="Public patch example.",
        instance=SimpleNamespace(context=["feature.py"], issue="Fix the issue behavior."),
    )
    sandbox = Mock(case=case, changed={"feature.py": {2, 3}})
    sandbox.verify.side_effect = lambda _source, repeats: reference_verdict(_observations(repeats), None)
    provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
    inputs = {}
    for context in ("full", "focused"):
        output = tmp_path / context
        output.mkdir()
        requests = []
        flags = ["check_test", *(["focused_refinement"] if context == "focused" else [])]
        with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=_request_response(requests)):
            histories = generate_pair(sandbox, provider, output, writer_interventions=flags,
                                      dispatch_limit=4, draft_dispatch_limit=4, feedback_policy="structured")
        assert len(requests) == 5
        draft_stage = output / "draft"
        draft_usage = json.loads((draft_stage / "usage.json").read_text())
        turns = draft_usage["sdk_turns"]
        draft_traces = _verify_trace(draft_stage, draft_usage)
        _verify_previews(draft_stage, turns, draft_traces)
        (draft_stage / "previews.json").rename(draft_stage / "omitted.json")
        with pytest.raises(FileNotFoundError):
            _verify_previews(draft_stage, turns)
        assert "observed_flip_requires_replays" in str(requests[2]["messages"])
        assert histories["baseline"] == histories["guided"]
        for arm, request in zip(("baseline", "guided"), requests[-2:], strict=True):
            stage = output / arm
            usage = json.loads((stage / "usage.json").read_text())
            traces = _verify_trace(stage, usage)
            inherited = _preview_event_ids(draft_traces) if context == "full" else frozenset()
            _verify_previews(stage, usage["sdk_turns"], traces, inherited)
            messages = str(request["messages"])
            assert ("ONLY_IN_DRAFT_TOOL_HISTORY" in messages) == (context == "full")
            assert "frozen draft bytes" in messages
            assert case.instance.issue in messages
            assert case.patch in messages
            assert ('"line": 3' in messages) == (arm == "guided")
            inputs[context, arm] = len(json.dumps(request["messages"]).encode())
    assert inputs["focused", "baseline"] < inputs["full", "baseline"]
    assert inputs["focused", "guided"] < inputs["full", "guided"]


@pytest.mark.parametrize("focused", [False, True])
@pytest.mark.parametrize("policy", ["scenario_extension", "preserve_on_gain"])
def test_scenario_extension_screens_and_audits_the_composed_file(tmp_path, focused, policy):
    from evalium.generation.selection import select_candidate
    from evalium.leakage.lineage import SourceLineage
    from evalium.leakage.scenario import verify_extension, verify_preservation

    draft = """import unittest
class Original(unittest.TestCase):
    def test_issue(self):
        self.assertEqual(len([1]), 1)
        return
"""
    addition = """import unittest
from math import sqrt
class Extra(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(sqrt(0), 0)
"""
    requests = []

    def respond(**request):
        requests.append(request)
        args = {"source": draft if len(requests) == 1 else addition, "behavior": "Check the public result."}
        message = {"role": "assistant", "tool_calls": [{
            "id": f"call-{len(requests)}", "type": "function",
            "function": {"name": "submit_test", "arguments": json.dumps(args)},
        }]}
        return ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}],
                             usage={"prompt_tokens": 20, "completion_tokens": 5})

    case = SimpleNamespace(base=tmp_path, head=tmp_path, patch="Public patch.",
                           instance=SimpleNamespace(context=[], issue="Fix the public result."))
    box = Mock(case=case, changed={"feature.py": {2, 3}})
    def observe(source, repeats):
        observations = _observations(repeats)
        if b"sqrt" in source:
            for ob in observations:
                if ob["revision"] == "head":
                    ob["changed_lines"]["feature.py"]["hit"] = [2, 3]
        return reference_verdict(observations, None)

    box.verify.side_effect = observe
    flags = [policy] + (["focused_refinement"] if focused else [])
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        histories = generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path,
                                  refinement_protocol="matched", writer_interventions=flags,
                                  dispatch_limit=2, draft_dispatch_limit=2)
    assert len(requests) == 3
    lineage = SourceLineage()
    for event in sorted(tmp_path.glob("*/trajectory/*/events/event-*.json")):
        lineage.record(event, json.loads(event.read_bytes()), {})
    for arm in ("baseline", "guided"):
        stage = tmp_path / arm
        rows = histories[arm]
        assert len(rows) == (3 if policy == "preserve_on_gain" else 2)
        assert select_candidate(rows, prefer_revision_on_tie=True)[0] is rows[-1]
        combined = stage / rows[-1]["artifact"]
        box.verify.assert_any_call(combined.read_bytes(), repeats=2)
        protocol = json.loads((stage / "protocol.json").read_text())
        original = "self.assertEqual(len([1]), 1)"
        extra = "self.assertEqual(sqrt(0), 0)"
        before = lineage._target(tmp_path, combined, original)
        after = lineage._target(tmp_path, combined, extra)
        assert before[0].parent.name == protocol["draft_conversation"]
        assert after[0].parent.name == protocol["revision_conversation"]
        assert lineage._target(tmp_path, combined, "import unittest") is None
        # A revision-only read must not clear a marker inherited from the draft.
        lineage._proofs = {("example.py", line): line for line in (original, extra)}
        for line in (original, extra):
            lineage._displays[after[0], line].append((after[1] - 1, "example.py", "earlier"))
        assert lineage.explain(tmp_path, tmp_path, combined, {extra}) == [extra]
        assert not lineage.explain(tmp_path, tmp_path, combined, {original})
        if policy == "preserve_on_gain":
            verify_preservation(stage, rows)
            assert rows[-1]["preserved_from"] == [sha(draft.encode()), sha(addition.encode())]
            with pytest.raises(ValueError):
                verify_preservation(stage, rows[:2])
            combined.write_text(addition)
            with pytest.raises(ValueError, match="Invalid preservation"):
                verify_preservation(stage, rows)
            continue
        assert rows[1]["scenario_extension"]["submission_sha256"] == sha(addition.encode())
        usage = json.loads((stage / "usage.json").read_text())
        traces = _verify_trace(stage, usage)
        verify_extension(stage, protocol, rows, usage["sdk_turns"], traces)
        combined.write_text(addition)
        rows[1]["sha256"] = sha(addition.encode())
        with pytest.raises(ValueError, match="recorded submission"):
            verify_extension(stage, protocol, rows, usage["sdk_turns"], traces)


def test_annotated_guidance_is_a_separate_arm_with_the_same_draft(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    for root in (base, head):
        root.mkdir()
        (root / "feature.py").write_text("def feature(value):\n    if value:\n        return value\n    return 0\n")
    case = SimpleNamespace(base=base, head=head, patch="Public patch.",
                           instance=SimpleNamespace(context=["feature.py"], issue="Return the value."))
    sandbox = Mock(case=case, changed={"feature.py": {2, 3}})
    sandbox.verify.side_effect = lambda _source, repeats: reference_verdict(_observations(repeats), None)
    provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
    requests = []
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=_request_response(requests)):
        generate_pair(sandbox, provider, tmp_path, arms=("baseline", "guided", "guided_context"),
                      writer_interventions=["check_test", "coverage_context"],
                      dispatch_limit=4, draft_dispatch_limit=4, feedback_policy="structured")
    common = json.loads((tmp_path / "guided/protocol.json").read_text())
    annotated = json.loads((tmp_path / "guided_context/protocol.json").read_text())
    assert annotated["draft_sha256"] == common["draft_sha256"]
    assert annotated["common_coverage_targets"] == common["common_coverage_targets"]
    assert "#TO_COVER" not in common["revision_prompt"]
    assert "3 #TO_COVER:         return value" in annotated["revision_prompt"]


def test_fallback_accepts_only_independently_qualified_incumbent(tmp_path):
    candidates = []
    for index, contents in enumerate((b"draft", b"revision"), start=1):
        name = f"candidate-{index}.py"
        (tmp_path / name).write_bytes(contents)
        candidates.append({"artifact": name, "sha256": sha(contents), "behavioral_candidate": True})
    draft, revision = candidates
    passed = {"behavioral_candidate": True, "p2p": {"passed": True}, "verdict": "scored",
              "observations": _observations(3)}
    failed = {**passed, "p2p": {"passed": False}, "verdict": "preexisting_panel_failed"}
    with patch("evalium.generation.final_selection.final_score", side_effect=[passed, failed]) as replay:
        success, ledger = relaunch_incumbent(None, tmp_path, candidates, revision, failed, prefer_revision_on_tie=True)
        no_replacement, _ = relaunch_incumbent(None, tmp_path, candidates, revision, failed, prefer_revision_on_tie=True)
    assert success == (draft, b"draft", passed)
    assert no_replacement is None
    assert [row["p2p"] for row in ledger] == [False, True]
    assert replay.call_args_list == [call(None, b"draft", audit=True)] * 2


@pytest.mark.parametrize("issue,import_path,exception_target,expected", [
    ("Support the `fill_value` keyword.", "pkg.api", "Client.__init__", True),
    ("Support fill_value.", "pkg.api", "__init__", True),
    ("Change unrelated behavior.", "pkg.api", "__init__", False),
    ("Support fill_value.", "pkg.api._impl", "Client.__init__", False),
])
def test_added_public_keyword_is_diagnostic_only(tmp_path, issue, import_path, exception_target, expected):
    for side, source in [("base", "class Client:\n    def __init__(self):\n        pass\n"),
                         ("head", "class Client:\n    def __init__(self, *, fill_value=None):\n        pass\n")]:
        path = tmp_path / side / "pkg/api/_impl.py"
        path.parent.mkdir(parents=True)
        path.write_text(source)
    case = SimpleNamespace(base=tmp_path / "base", head=tmp_path / "head", instance=SimpleNamespace(issue=issue))
    sandbox = object.__new__(Sandbox)
    sandbox.case = case
    sandbox.changed = {"pkg/api/_impl.py": {2}}
    old = {"revision": "base", "status": "error", "exception": "TypeError", "in_test_body": True, "test_line": 3,
           "detail": f"TypeError: {exception_target}() got an unexpected keyword argument 'fill_value'"}
    head = {"revision": "head", "status": "passed"}
    source = f"from {import_path} import Client as C\ndef test_case():\n    C(fill_value=1)\n".encode()
    with patch.object(sandbox, "observe", side_effect=[old, head] * 2):
        score = sandbox.verify(source, repeats=2)
    assert score["raw_flip"] and score["stable_flip"]
    assert not score["behavioral_candidate"]
    assert ("api_failure_evidence" in score) == expected
    if expected:
        assert score["api_failure_evidence"]["path"] == "pkg/api/_impl.py"


@pytest.mark.parametrize("reverse", [False, True])
def test_paired_focus_changes_only_guided_history(tmp_path, reverse):
    from evalium.benchmark import generation_arms

    for path in ("base", "head"):
        root = tmp_path / path
        root.mkdir()
        (root / "feature.py").write_text("# ONLY_IN_DRAFT_TOOL_HISTORY\n")
    case = SimpleNamespace(base=tmp_path / "base", head=tmp_path / "head", patch="Public patch.",
                           instance=SimpleNamespace(context=["feature.py"], issue="Return the value."))
    sandbox = Mock(case=case, changed={"feature.py": {2, 3}})
    sandbox.verify.side_effect = lambda _source, repeats: reference_verdict(_observations(repeats), None)
    provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
    flags = ["check_test", "paired_focus"]
    arms = generation_arms(writer_interventions=flags)
    assert arms == ["baseline", "guided", "guided_focused"]
    if reverse:
        arms[1:] = arms[:0:-1]
    requests = []
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=_request_response(requests)):
        histories = generate_pair(sandbox, provider, tmp_path, arms=arms, writer_interventions=flags,
                                  dispatch_limit=4, draft_dispatch_limit=4, feedback_policy="structured")
    assert len(requests) == 6
    assert histories["baseline"] == histories["guided"] == histories["guided_focused"]
    protocols = {}
    for arm, request in zip(arms, requests[3:], strict=True):
        stage = tmp_path / arm
        protocols[arm] = json.loads((stage / "protocol.json").read_text())
        assert "focused_refinement.md" in protocols[arm]["prompts"]["asset_sha256"]
        messages = str(request["messages"])
        assert ("ONLY_IN_DRAFT_TOOL_HISTORY" in messages) == (arm != "guided_focused")
        assert ('"line": 3' in messages) == (arm != "baseline")
        assert "frozen draft bytes" in messages
        assert json.loads((stage / "usage.json").read_text())["dispatch_limit"] == 4
    a, b = protocols["guided"], protocols["guided_focused"]
    assert b["revision_prompt"].endswith(a["revision_prompt"])
    for key in ("draft_sha256", "draft_conversation", "common_coverage_targets"):
        assert a[key] == b[key]
    from evalium.leakage.inventory import _verify_paired_focus
    _verify_paired_focus(tmp_path)
    b["draft_sha256"] = "mismatched"
    (tmp_path / "guided_focused/protocol.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="paired refinement"):
        _verify_paired_focus(tmp_path)
    for invalid in ("focused_refinement", "coverage_context", "skip_saturated"):
        with pytest.raises(ValueError):
            generation_arms(writer_interventions=[invalid, "paired_focus"])


@pytest.mark.parametrize("separate_reviewer", [False, True])
def test_last_writer_opportunity_after_review_is_charged_once(tmp_path, separate_reviewer):
    for root in (tmp_path / "base", tmp_path / "head"):
        root.mkdir()
        (root / "feature.py").write_text("def get(): return 1\n")
    case = SimpleNamespace(base=tmp_path / "base", head=tmp_path / "head", patch="Public patch.",
                           instance=SimpleNamespace(context=["feature.py"], issue="Return the value."))
    box = Mock(case=case, changed={"feature.py": {2, 3}})
    box.verify.side_effect = lambda _source, repeats: reference_verdict(_observations(repeats), None)
    provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
    requests = []
    steps = [
        ("submit_test", {"behavior": "Check the value.", "source": "draft"}),
        ("read_source", {"path": "feature.py"}),
        ("submit_test", {"behavior": "Check both values.", "source": "guided revision"}),
        ("record_review", {"gap": None}),
        ("submit_test", {"behavior": "Check a boundary.", "source": "judge revision"}),
    ]

    def respond(**request):
        name, args = steps[len(requests)]
        requests.append({tool["function"]["name"] for tool in request["tools"]})
        message = {"role": "assistant", "tool_calls": [{
            "id": f"call-{len(requests)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}],
                             usage={"prompt_tokens": 20, "completion_tokens": 5})

    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        histories = generate_pair(box, provider, tmp_path, arms=["guided", "judge"],
                                  refinement_protocol="matched", dispatch_limit=2,
                                  judge_provider=provider if separate_reviewer else None,
                                  writer_interventions=["final_submission"])
    assert len(requests) == len(steps)
    assert "read_source" in requests[0] and "read_source" in requests[1]
    assert requests[2:] == [{"submit_test"}, {"record_review"}, {"submit_test"}]
    for arm in ("guided", "judge"):
        assert len(histories[arm]) == 2
        stage = tmp_path / arm
        usage = json.loads((stage / "usage.json").read_text())
        debit = int(arm == "judge" and separate_reviewer)
        assert usage["dispatch_count"] == usage["final_submission_dispatch"] == 2 - debit
        protocol = json.loads((stage / "protocol.json").read_text())
        assert "final_submission.md" in protocol["prompts"]["asset_sha256"]
        assert "model.py" in protocol["prompts"]["final_submission_sha256"]
        remaining = 1 if arm == "judge" else 2
        assert f"including this one: {remaining}" in protocol["revision_prompt"]
