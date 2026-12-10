import json
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.case import sha
from evalium.generation.final_selection import relaunch_incumbent
from evalium.generation.tools.submission import CandidateReviewer, SubmitTest
from evalium.leakage.inventory import _verify_previews, _verify_trace
from evalium.provider import Provider
from evalium.sandbox import Sandbox, reference_verdict


def _observations(repeats):
    replay = [
        {"revision": "base", "status": "assertion_failure", "exception": "AssertionError",
         "in_test_body": True, "test_line": 5},
        {"revision": "head", "status": "passed",
         "changed_lines": {"feature.py": {"eligible": [2, 3], "hit": [2]}}},
    ]
    return [dict(ob) for _ in range(repeats) for ob in replay]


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
        with patch("openhands.sdk.llm.llm.litellm_completion", side_effect=_request_response(requests)):
            histories = generate_pair(sandbox, provider, output, writer_interventions=flags,
                                      dispatch_limit=4, draft_dispatch_limit=4, feedback_policy="structured")
        assert len(requests) == 5
        draft_stage = output / "draft"
        turns = json.loads((draft_stage / "usage.json").read_text())["sdk_turns"]
        _verify_previews(draft_stage, turns)
        (draft_stage / "previews.json").rename(draft_stage / "omitted.json")
        with pytest.raises(FileNotFoundError):
            _verify_previews(draft_stage, turns)
        assert "observed_flip_requires_replays" in str(requests[2]["messages"])
        assert histories["baseline"] == histories["guided"]
        for arm, request in zip(("baseline", "guided"), requests[-2:], strict=True):
            stage = output / arm
            usage = json.loads((stage / "usage.json").read_text())
            _verify_trace(stage, usage)
            messages = str(request["messages"])
            assert ("ONLY_IN_DRAFT_TOOL_HISTORY" in messages) == (context == "full")
            assert "frozen draft bytes" in messages
            assert case.instance.issue in messages
            assert case.patch in messages
            assert ('"line": 3' in messages) == (arm == "guided")
            inputs[context, arm] = len(json.dumps(request["messages"]).encode())
    assert inputs["focused", "baseline"] < inputs["full", "baseline"]
    assert inputs["focused", "guided"] < inputs["full", "guided"]


def test_fallback_accepts_only_independently_qualified_incumbent(tmp_path):
    candidates = []
    for index, contents in enumerate((b"draft", b"revision"), start=1):
        name = f"candidate-{index}.py"
        (tmp_path / name).write_bytes(contents)
        candidates.append({"artifact": name, "sha256": sha(contents), "behavioral_candidate": True})
    draft, revision = candidates
    passed = {"behavioral_candidate": True, "p2p": {"passed": True}, "verdict": "scored"}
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
