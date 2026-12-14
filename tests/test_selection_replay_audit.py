import json
from unittest.mock import patch

import pytest

from evalium.case import sha
from evalium.evaluation import verdict
from evalium.generation.final_selection import relaunch_incumbent
from evalium.leakage import audit_experiment
from evalium.sandbox import reference_verdict


def _score(passes_panel):
    base = {"revision": "base", "status": "assertion_failure", "exception": "AssertionError",
            "in_test_body": True, "test": "test_case", "detail": "AssertionError: wrong value"}
    head = {"revision": "head", "status": "passed", "test": "test_case"}
    score = reference_verdict([base, head] * 3, None)
    score["p2p"] = {
        "baseline": [{"revision": side, "status": "passed"} for side in ("base", "head")],
        "with_candidate": {**head, "panel": {"status": "passed" if passes_panel else "panel_failure"}},
        "passed": passes_panel,
    }
    return {**score, "verdict": verdict(score)}


@pytest.fixture
def fallback_run(tmp_path):
    def write(path, data):
        path = tmp_path / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return path

    write("developer/comparison.json", [{"instance": "pr", "developer_tests": ["test.py::test_hidden"]}])
    prefix = "models/m/pr"
    flags = ["qualified_fallback"]
    settings = {"writer_interventions": flags, "evidence_schema": 4, "instances": ["pr"]}
    write("experiment.json", {**settings, "models": [{"label": "m", "model": "writer"}],
                              "contrast": "off", "panel_hashes": {}})
    write("models/m/cohort.json", {**settings, "model": "writer", "arms": ["baseline", "guided"]})
    write(f"{prefix}/result.json", {"instance": "pr", "runs": [{"arm": "baseline", "status": "evaluated"},
                                        {"arm": "guided", "status": "no_shared_draft"}]})
    write(f"{prefix}/baseline/protocol.json", {"arm": "baseline", "writer_interventions": flags,
                                              "revision_conversation": "b" * 32})
    for name, cid in (("draft", "a" * 32), ("baseline", "b" * 32)):
        write(f"{prefix}/{name}/usage.json", {"sdk_turns": [
            {"conversation_id": cid, "start_event_index": 0, "event_count": 1},
        ]})
        trace = f"{prefix}/draft/trajectory/{cid}"
        write(f"{trace}/base_state.json", {"id": cid, "leaf_event_id": "evt"})
        write(f"{trace}/events/event-00000-evt.json", {"id": "evt"})

    stage = tmp_path / prefix / "baseline"
    screened = []
    for index in range(1, 4):
        artifact = f"candidate-{index}.py"
        source = f"def test_case(): assert target() == {index}\n".encode()
        (stage / artifact).write_bytes(source)
        screened.append({"artifact": artifact, "sha256": sha(source), "behavioral_candidate": True,
                         "observations": [{"revision": "head", "status": "passed", "changed_lines": {
                             "api.py": {"eligible": [1, 2, 3], "hit": list(range(1, index + 1))},
                         }}]})
    (stage.parent / "draft" / screened[0]["artifact"]).write_bytes((stage / screened[0]["artifact"]).read_bytes())
    write(f"{prefix}/draft/screening.json", screened[:1])
    write(f"{prefix}/baseline/screening.json", screened)
    with patch("evalium.generation.final_selection.final_score", side_effect=[_score(False), _score(True)]):
        restored, ledger = relaunch_incumbent(None, stage, screened, screened[-1], _score(False),
                                              prefer_revision_on_tie=False)
    selected, candidate, score = restored
    (stage / "selected.py").write_bytes(candidate)
    report = {"generation": {"selected": selected["artifact"], "prefer_revision_on_equal_coverage": False,
                             "selection_reason": "qualified_incumbent_after_final_replay"},
              "candidate_sha256": selected["sha256"], "score": score, "selection_replays": ledger}
    return write(f"{prefix}/baseline/report.json", report)


@pytest.mark.parametrize("problem", ["missing", "altered_sha", "altered_bytes", "out_of_order", "skipped_trial",
                                     "false_verdict", "wrong_selection", "missing_observations", "altered_policy"])
def test_audit_checks_fallback_ledger_and_execution_provenance(tmp_path, fallback_run, problem):
    assert audit_experiment(tmp_path)["status"] == "clean"
    report = json.loads(fallback_run.read_bytes())
    ledger = report["selection_replays"]
    if problem == "missing":
        report.pop("selection_replays")
    elif problem == "altered_sha":
        ledger[1]["sha256"] = "a" * 64
    elif problem == "altered_bytes":
        (fallback_run.parent / ledger[1]["artifact"]).write_text("def test_altered(): pass\n")
    elif problem == "out_of_order":
        ledger[0], ledger[1] = ledger[1], ledger[0]
    elif problem == "skipped_trial":
        ledger.pop(1)
    elif problem == "false_verdict":
        ledger[1]["p2p"] = True
    elif problem == "wrong_selection":
        (fallback_run.parent / "selected.py").write_text("def test_altered(): pass\n")
    elif problem == "altered_policy":
        report["generation"]["prefer_revision_on_equal_coverage"] = True
    else:
        ledger[1].pop("evidence")
    fallback_run.write_text(json.dumps(report))
    audit = audit_experiment(tmp_path)
    assert audit["status"] == "insufficient_evidence"
    assert any("/baseline:" in gap for gap in audit["evidence_gaps"])


def test_audit_reports_missing_execution_evidence_in_historical_fallback_summaries(tmp_path, fallback_run):
    for file in (tmp_path / "experiment.json", tmp_path / "models/m/cohort.json"):
        data = json.loads(file.read_bytes())
        file.write_text(json.dumps({**data, "evidence_schema": 3}))
    report = json.loads(fallback_run.read_bytes())
    for trial in report["selection_replays"]:
        trial.pop("evidence")
    fallback_run.write_text(json.dumps(report))
    audit = audit_experiment(tmp_path)
    assert audit["status"] == "insufficient_evidence"
    assert any("fallback trial observations were not recorded" in gap for gap in audit["evidence_gaps"])
