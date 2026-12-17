"""A frozen execution audit provides evidence pointers without grading intent."""
import json
import pytest

from evalium.artifacts import write_json
from evalium.case import sha
from evalium.experiment.candidate_audit import _diagnose, audit_candidates, main
from evalium.oracles import neutralize


SOURCE = b"""def test_case():
    try:
        inspect.getsource(target)
    except Exception:
        return
    def helper():
        pytest.skip()
    assert False
"""


def build(root, *, observations=True, identity="test_case", hits=([], [], []), eligible=(9,)):
    base = dict(revision="base", status="assertion_failure", test=identity, in_test_body=True,
                exception="AssertionError", detail="private", test_line=8)
    heads = [dict(revision="head", test=identity, status="passed",
                  test_body_changed_lines={"x.py": {"eligible": list(eligible), "hit": hit}}) for hit in hits]
    panel = [dict(revision=revision, status="passed") for revision in ("base", "head")]
    rows = [item for head in heads for item in (base, head)]
    score = dict(observations=rows, p2p=dict(baseline=panel, passed=True,
                 with_candidate=dict(revision="head", status="passed", panel=dict(status="passed"))))
    report = dict(instance="example", candidate_sha256=sha(SOURCE), generation=dict(model="agent", guided=True))
    if observations:
        report["score"] = score
    (root / "candidate.py").write_bytes(SOURCE)
    store(root, report)
    return report


def store(root, report):
    write_json(root / "report.json", report)
    write_json(root / "freeze.json", [dict(instance="example", model="agent", guided=True,
               candidate="candidate.py", report="report.json", candidate_sha256=sha(SOURCE),
               report_sha256=sha((root / "report.json").read_bytes()))])


def test_cli_reports_syntax_and_stable_runtime_without_importing_candidate(tmp_path, capsys):
    build(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    main([str(tmp_path), "--expected-freeze-sha256", sha(before["freeze.json"])])
    data = capsys.readouterr().out
    assert "private" not in data
    report = json.loads(data)
    assert report["scope"] == "diagnostic_only"
    row, = report["rows"]
    assert row["current_evidence"]["failure_kind"] == "assertion_in_test"
    assert row["test_body_reach"] == dict(status="no_hit", eligible=1, stable_hits=0)
    assert [(s["kind"], s["line"], s["at_base_failure"]) for s in row["review_signals"]] == [
        ("source_introspection", 3, False), ("exception_suppressed", 4, False),
        ("return_before_failure_site", 5, False), ("literal_assertion", 8, True)]
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("file", ["candidate.py", "report.json"])
def test_reject_stale_references(tmp_path, file):
    build(tmp_path)
    with pytest.raises(ValueError, match="freeze digest"):
        audit_candidates(tmp_path, expected_freeze_sha256="wrong")
    (tmp_path / file).write_bytes(b"changed")
    with pytest.raises(ValueError, match="verification"):
        audit_candidates(tmp_path)


@pytest.mark.parametrize("options,status", [
    (dict(identity="other_test"), "unresolved_test_source"),
    (dict(identity=None), "unresolved_test_identity"),
    (dict(observations=False), "missing_execution"),
])
def test_missing_inputs_remain_in_denominator(tmp_path, options, status):
    build(tmp_path, **options)
    report = audit_candidates(tmp_path)
    assert report["frozen_entries"] == 1
    assert report["status_counts"] == {status: 1}
    assert "current_evidence" not in report["rows"][0]


@pytest.mark.parametrize("options,status", [
    (dict(eligible=[]), "no_executable_targets"),
    (dict(hits=[[9], [], [9]]), "intermittent_hit"),
    (dict(hits=[[9]] * 3), "stable_hit"),
    (dict(hits=[[19]] * 3), "unmeasured"),
])
def test_missing_or_unstable_coverage_is_not_a_zero(tmp_path, options, status):
    build(tmp_path, **options)
    row, = audit_candidates(tmp_path)["rows"]
    assert row["test_body_reach"]["status"] == status


def test_counterfactual_check_requires_bound_edit_and_repeats(tmp_path):
    report = build(tmp_path)
    score = report["score"]
    modified, check = neutralize(SOURCE, 8)
    removed = [dict(test="test_case", status="passed", revision=r) for r in ("base", "head") * 2]
    score["assertion_audit"] = dict(observations=removed, candidate_sha256=sha(SOURCE), line=8,
                                    check=check, diagnostic_sha256=sha(modified))
    store(tmp_path, report)
    assert audit_candidates(tmp_path)["rows"][0]["without_failing_check"] == "flip_removed"
    score["assertion_audit"]["diagnostic_sha256"] = "another-edit"
    store(tmp_path, report)
    with pytest.raises(ValueError, match="intervention"):
        audit_candidates(tmp_path)


def test_nested_assertion_audit_keeps_the_replay_call_site(tmp_path):
    # The real failure is in the helper at line 7; the test invokes it at line 8.
    source = SOURCE.replace(b"        pytest.skip()\n    assert False", b"        assert False\n    helper()")
    score = build(tmp_path)["score"]
    for row in score["observations"]:
        if row["revision"] == "base":
            row["assertion_line"] = 7
    modified, check = neutralize(source, 7)
    removed = [dict(test="test_case", status="passed", revision=r) for r in ("base", "head") * 2]
    score["assertion_audit"] = dict(observations=removed, candidate_sha256=sha(source), line=7,
                                    check=check, diagnostic_sha256=sha(modified))
    result = _diagnose(source, score)
    assert result["base_failure_line"] == 8
    assert result["without_failing_check"] == "flip_removed"
    score["observations"][0]["assertion_line"] = 8
    with pytest.raises(ValueError, match="intervention"):
        _diagnose(source, score)


def test_reject_false_panel_claim(tmp_path):
    report = build(tmp_path)
    report["score"]["p2p"]["passed"] = False
    store(tmp_path, report)
    with pytest.raises(ValueError, match="P2P"):
        audit_candidates(tmp_path)
