"""Export the scored evidence without exporting SDK transcripts or model credentials."""

import argparse
import json
from pathlib import Path

from evalium.case import sha
from evalium.results import write_json
from evalium.study import read_frozen


def read(path):
    return json.loads(path.read_bytes())


def export(root):
    result = read(root / "results.json")
    design = read(root / "design.json")
    if result["design_sha256"] != sha((root / "design.json").read_bytes()):
        raise ValueError("Design digest mismatch")
    if set(result["cases"]) != {s["instance"] for s in design["cases"]}:
        raise ValueError("Study is still in progress")
    for spec in design["cases"]:
        path = root / spec["instance"]
        case = result["cases"][spec["instance"]]
        if "split" in spec:
            case["split"] = spec["split"]
        for stage, usage in case.get("usage", {}).items():
            ledger = read(path / stage / "usage.json")
            usage["blocked_reason"] = ledger["blocked_reason"]
            usage["usage_complete"] = ledger["usage_complete"]
        if case["status"] not in {
            "complete",
            "incomplete_panel",
            "reference_control_failed",
        }:
            continue
        raw = read(path / "panel-results.json")
        if raw["panel_sha256"] != spec["panel_sha256"]:
            raise ValueError("Scored panel differs from the planned panel")
        case.update(
            image_id=raw["image_id"],
            calibrated_variants={r["id"]: r["status"] for r in raw["variants"]},
            review=read(path / "judge/behavior-review.json"),
        )
        draft = (path / "draft/candidate-1.py").read_bytes()
        case["draft"] = draft.decode()
        case["freeze_manifest"] = read_frozen(path / "frozen")
        for item in case["freeze_manifest"]:
            arm = item["arm"]
            protocol = read(path / arm / "protocol.json")
            if protocol["draft_sha256"] != sha(draft):
                raise ValueError("Arms do not share the recorded draft")
            if case["status"] == "reference_control_failed":
                case["arms"][arm] = {
                    "candidate_sha256": item["candidate_sha256"],
                    "partial_fix_score": None,
                    "accepts_controls": None,
                }
            row = case["arms"][arm]
            if row["candidate_sha256"] != item["candidate_sha256"]:
                raise ValueError("Selected source differs from scored source")
            reference = next(
                (c["reference"] for c in raw["candidates"] if c["arm"] == arm),
                {"verdict": "unevaluated", "observations": []},
            )
            row["reference_verdict"] = reference["verdict"]
            row["reference_replays"] = [
                {
                    key: obs[key]
                    for key in ("revision", "status", "exception", "detail")
                    if key in obs
                }
                for obs in reference["observations"]
            ]
            row["source"] = (path / "frozen" / item["candidate"]).read_text()
            row["frozen_report_text"] = (path / "frozen" / item["report"]).read_text()
            row["selection_reason"] = json.loads(row["frozen_report_text"])[
                "generation"
            ]["selection_reason"]
            row["coverage_lines_shown"] = protocol["uncovered_changed_lines_shown"]
            row["coverage_arcs_shown"] = protocol["uncovered_changed_branches_shown"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    write_json(args.destination, export(args.run))
