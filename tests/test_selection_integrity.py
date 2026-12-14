"""Default selection needs the same byte and ownership checks as fallback."""
import json

import pytest

from evalium.artifacts import write_json
from evalium.case import Instance, sha
from evalium.leakage.inventory import _inventory
from evalium.leakage.selection import verify_frozen_selections, verify_selection_replays
from evalium.study import freeze, read_frozen


@pytest.fixture
def selection(tmp_path):
    instance = Instance.load("psf__requests-1142")
    case = tmp_path / "models" / "m" / instance.instance_id
    stage = case / "baseline"
    stage.mkdir(parents=True)
    rows = []
    for index in (1, 2):
        name = f"candidate-{index}.py"
        data = f"assert result == {index}".encode()
        (stage / name).write_bytes(data)
        rows.append({"artifact": name, "sha256": sha(data), "behavioral_candidate": False})
    write_json(stage / "screening.json", rows)
    (stage / "selected.py").write_bytes(data)
    report = {
        "instance": case.name, "base_commit": instance.base_commit, "patch_sha256": instance.patch_sha256,
        "candidate_sha256": sha(data),
        "generation": {"arm": "baseline", "model": "writer", "guided": False,
                       "selected": name, "selection_reason": "last_unsuccessful",
                       "prefer_revision_on_equal_coverage": False},
    }
    write_json(stage / "report.json", report)
    write_json(case / "result.json", {"instance": case.name, "runs": [
        {"arm": "baseline", "status": "evaluated", "candidate_sha256": sha(data)},
        {"arm": "guided", "status": "no_shared_draft"},
    ]})
    write_json(tmp_path / "experiment.json", {"models": [{"label": "m", "model": "writer"}],
                                              "instances": [case.name], "contrast": "off", "panel_hashes": {}})
    write_json(case.parent / "cohort.json", {"model": "writer", "arms": ["baseline", "guided"],
                                            "instances": [case.name]})
    write_json(stage / "protocol.json", {"arm": "baseline"})
    return stage, rows, report


@pytest.mark.parametrize("mutation", ["selected", "candidate", "other", "digest", "path", "mismatch",
                                      "different_choice", "reason", "report_missing", "duplicate", "linked"])
def test_ordinary_selection_enforces_screened_bytes_and_policy(selection, mutation):
    stage, rows, report = selection
    verify_selection_replays(stage, rows, enabled=False)
    if mutation in {"selected", "candidate", "other"}:
        name = {"selected": "selected.py", "candidate": rows[1]["artifact"], "other": rows[0]["artifact"]}[mutation]
        (stage / name).write_bytes(b"edited")
    elif mutation == "digest":
        rows[-1]["sha256"] = sha(b"wrong")
    elif mutation == "path":
        rows[-1]["artifact"] = "../candidate-2.py"
    elif mutation == "mismatch":
        report["candidate_sha256"] = rows[0]["sha256"]
    elif mutation == "different_choice":
        report["candidate_sha256"] = rows[0]["sha256"]
        report["generation"]["selected"] = rows[0]["artifact"]
        (stage / "selected.py").write_bytes((stage / rows[0]["artifact"]).read_bytes())
    elif mutation == "reason":
        report["generation"]["selection_reason"] = "first_behavioral_flip"
    elif mutation == "duplicate":
        rows.append(rows[-1])
    elif mutation == "linked":
        (stage / "selected.py").unlink()
        (stage / "selected.py").symlink_to(rows[-1]["artifact"])
    write_json(stage / "report.json", report)
    if mutation == "report_missing":
        (stage / "report.json").unlink()
    with pytest.raises(ValueError):
        verify_selection_replays(stage, rows, enabled=False)


def test_hardening_does_not_apply_default_coverage_selector(selection):
    stage, rows, report = selection
    incumbent = rows[0]
    report["hardening"] = {"selected": incumbent["artifact"], "selected_sha256": incumbent["sha256"]}
    report["candidate_sha256"] = incumbent["sha256"]
    report["generation"].update(selected=incumbent["artifact"], selection_reason="hardening_incumbent")
    (stage / "selected.py").write_bytes((stage / incumbent["artifact"]).read_bytes())
    write_json(stage / "report.json", report)
    verify_selection_replays(stage, rows, enabled=False, hardening=True)
    with pytest.raises(ValueError):
        verify_selection_replays(stage, rows, enabled=False)


@pytest.mark.parametrize("mutation", ["report", "selected", "screened", "result", "missing_digest", "extra", "removed"])
def test_frozen_and_live_forks_are_bound_even_if_freeze_still_valid(tmp_path, selection, mutation):
    stage, rows, report = selection
    frozen = tmp_path / "frozen"
    freeze([stage], frozen)
    verify_frozen_selections(tmp_path, read_frozen(frozen))
    if mutation == "report":
        write_json(stage / "report.json", {**report, "note": "changed after freeze"})
    elif mutation == "selected":
        (stage / "selected.py").write_bytes(b"another test")
    elif mutation == "screened":
        (stage / rows[-1]["artifact"]).write_bytes(b"another test")
    else:
        path = stage.parent / "result.json"
        result = json.loads(path.read_bytes())
        if mutation == "result":
            result["runs"][0]["candidate_sha256"] = rows[0]["sha256"]
        elif mutation == "missing_digest":
            del result["runs"][0]["candidate_sha256"]
        elif mutation == "extra":
            result["runs"][1]["status"] = "evaluated"
            (stage.parent / "guided").mkdir()
            write_json(stage.parent / "guided/protocol.json", {"arm": "guided"})
        else:
            result["runs"][0]["status"] = "provider_unavailable"
        write_json(path, result)
    with pytest.raises(ValueError, match="missing result candidate digest" if mutation == "missing_digest" else None):
        verify_frozen_selections(tmp_path, read_frozen(frozen))
    assert any("frozen selection:" in problem for problem in _inventory(tmp_path))
