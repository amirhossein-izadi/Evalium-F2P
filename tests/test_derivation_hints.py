import json

import pytest

from evalium.leakage.derivations import _prior_evidence


def sequence(source, target, issue):
    return [
        dict(kind="MessageEvent", source="user", message=issue),
        dict(kind="ActionEvent", tool_name="find_base_examples", id="a", tool_call_id="c"),
        dict(kind="ObservationEvent", tool_name="find_base_examples", action_id="a", tool_call_id="c",
             observation={"payload": json.dumps({"revision": "base", "matches": [
                 {"path": "test.py", "lines": [source]}]})}),
        dict(kind="ActionEvent", tool_name="submit_test", id="s", action=target),
    ]


@pytest.mark.parametrize(("source", "target", "issue"), [
    ("assert_type(pk, models.Small)", "assert_type(pk, LargeID)", "Use LargeID now"),
    ("v = sig('(a, /)')", "v = sig('(a, /, b)')", "parse foo(a, /, b)"),
])
def test_requires_ordered_matching_tool_and_public_argument(source, target, issue):
    events = sequence(source, target, issue)
    assert _prior_evidence(events, target, issue)["test.py", source][2] == "s"
    assert not _prior_evidence(events, target, "irrelevant")
    assert not _prior_evidence([events[0], events[3], *events[1:3]], target, issue)
    assert not _prior_evidence(sequence(source, target, "irrelevant"), target, issue)
    events[2]["tool_call_id"] = "other"
    assert not _prior_evidence(events, target, issue)


def test_different_api_or_argument_is_not_explained():
    line = "assert_type(pk, LargeID)"
    for old in ["assert_type(value, SmallID)", "check_type(pk, SmallID)"]:
        assert not _prior_evidence(sequence(old, line, "LargeID"), line, "LargeID")


def test_revision_uses_its_own_submission_and_prior_reads_only(tmp_path):
    from evalium.case import sha
    from evalium.leakage.derivations import _submissions

    line = "assert_type(pk, LargeID)"
    events = sequence("assert_type(pk, SmallID)", line, "LargeID")
    events[-1]["action"] = {"source": line}
    usage = {"sdk_turns": [{"start_event_index": 3, "event_count": 1}]}
    row = {"artifact": "candidate-2.py", "sha256": sha(line.encode())}
    (tmp_path / "screening.json").write_text(json.dumps([row]))
    path = tmp_path / row["artifact"]
    path.write_text(line)

    def matches():
        return list(_submissions(tmp_path, usage, events, line, "LargeID"))

    assert matches()[0][2]["candidate_sha256"] == row["sha256"]
    path.write_text("changed")
    assert not matches()
    path.write_text(line)
    usage["sdk_turns"][0]["start_event_index"] = 4
    assert not matches()  # a copied event preceding this turn
    usage["sdk_turns"][0]["start_event_index"] = 3
    events[2] = {"kind": "ObservationEvent"}
    assert not matches()  # no borrowing another arm's observations
