import json
from types import SimpleNamespace

import pytest

from evalium.artifacts import write_json
from evalium.benchmark import generation_arms
from evalium.case import sha
from evalium.generation.saturation import record_skip, saturated
from evalium.generation.selection import coverage_targets
from evalium.leakage.inventory import _stage_errors


def candidate():
    before = dict(revision="base", status="assertion_failure", in_test_body=True,
                  exception="AssertionError", detail="AssertionError: wrong result")
    after = dict(revision="head", status="passed", changed_lines={"a.py": {"eligible": [3], "hit": [3]}},
                 changed_branches={"a.py": {"eligible": [], "hit": []}})
    return dict(behavioral_candidate=True, observations=[before, after, before, after],
                sha256=sha(b"test"), artifact="candidate-1.py")


def test_no_skip_for_incomplete_or_vacuous_evidence():
    row = candidate()
    assert saturated(row)
    assert not saturated(dict(row, behavioral_candidate=False))
    assert not saturated(dict(row, observations=row["observations"][:2]))
    for change in ({"coverage_measured": False}, {"changed_lines": {}},
                   {"changed_lines": {"a.py": {"eligible": [3], "hit": []}}},
                   {"changed_branches": {"a.py": {"eligible": [[1, 3]], "hit": []}}}):
        row = candidate()
        row["observations"][1].update(change)
        assert not saturated(row)
    row = candidate()
    del row["observations"][1]["changed_branches"]
    assert not saturated(row)


def test_no_skip_with_other_selection_rules():
    for settings in ({"judge": True}, {"contrast": True}, {"refinement_protocol": "contract"}):
        with pytest.raises(ValueError, match="strict"):
            generation_arms(writer_interventions=["skip_saturated"], **settings)
    with pytest.raises(ValueError, match="strict"):
        generation_arms(writer_interventions=["skip_saturated", "qualified_fallback"])


def test_zero_call_evidence_rejects_unreported_or_tampered_work(tmp_path):
    row = candidate()
    root = tmp_path / "draft"
    root.mkdir()
    (root / "candidate-1.py").write_bytes(b"test")
    write_json(root / "screening.json", [row])
    write_json(root / "usage.json", {"model": "m", "sdk_turns": [{"conversation_id": "d"}]})
    draft = SimpleNamespace(candidate=row, source=b"test", anchor_name=row["artifact"],
                            provenance={"writer_interventions": ["skip_saturated"], "draft_conversation": "d"},
                            targets=coverage_targets(row))
    stage = tmp_path / "guided"
    assert record_skip(stage, draft, "m") == [row]
    (stage / "selected.py").write_bytes(b"test")
    protocol = json.loads((stage / "protocol.json").read_text())
    write_json(stage / "report.json", {"candidate_sha256": row["sha256"], "generation": {
        "model": "m", "arm": "guided", "selected": row["artifact"], "protocol": protocol,
        "prefer_revision_on_equal_coverage": False}})

    def errors(preference=False):
        return _stage_errors(tmp_path, tmp_path, ["guided"], False,
                             refinement_protocol="legacy", expected_preference=preference)

    assert not errors()
    assert errors(True)
    (stage / "selected.py").write_bytes(b"other")
    assert errors()
    (stage / "selected.py").write_bytes(b"test")
    usage = json.loads((stage / "usage.json").read_text())
    write_json(stage / "usage.json", {**usage, "dispatch_count": 1})
    assert errors()
    write_json(stage / "usage.json", usage)
    (stage / "trajectory").mkdir()
    assert errors()
