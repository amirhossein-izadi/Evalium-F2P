"""Export compact, origin-symmetric results from measured panels and the development trial."""
import argparse
import json
from pathlib import Path

from evalium.discrimination import score_panel


def read(path):
    return json.loads(path.read_text())


def scores(record):
    keys = ("reference_eligible", "accepts_controls", "partial_fix_score", "identification_bounds")
    return {**{k: record[k] for k in keys},
            "variants": {v: {k: r[k] for k in ("outcome", "assertion_only_outcome")}
                         for v, r in record["variants"].items()}}


def panel(path):
    data = score_panel(read(path))
    keys = ("instance", "base_commit", "panel_sha256", "image_id", "status", "scoring_protocol")
    human = data.get("developer_reference", {})
    return {**{k: data.get(k) for k in keys}, "original_test_status": human.get("status"),
            "assigned_original_selectors": human.get("developer_tests", []),
            "originals": {name: scores(row) for name, row in data.get("developer_scores", {}).items()},
            "generated": {row["arm"]: {**scores(row), "candidate_sha256": row["candidate_sha256"]}
                          for row in data["candidates"]}}


def coverage(path):
    result = {}
    for case in read(path):
        arms = {}
        for run in case["generated"]:
            if run["status"] != "replayed":
                arms[run["arm"]] = {"status": run["status"]}
                continue
            scopes = {}
            for scope, files in run["coverage_overlap_by_scope"].items():
                if files is None:
                    scopes[scope] = None
                    continue
                scopes[scope] = {key: sum(len(value[key]) for value in files.values())
                                 for key in ("eligible", "shared", "generated_only", "developer_only")}
            arms[run["arm"]] = {"candidate_sha256": run["candidate_sha256"], "scopes": scopes}
        result[case["instance"]] = {"developer_selectors": case.get("developer_relevant_tests", []),
                                    "arms": arms}
    return result


def calibration(directory):
    data = read(directory / "calibration.json")
    checks = read(directory / "retention.json")
    for row in data["cases"]:
        key = row["missing"] or "complete"
        row["review"].pop("response_id", None)
        for arm, value in row["arms"].items():
            value["value_substitutions"] = {op: x["outcome"] for op, x in checks[key][arm].items()}
            usage = read(directory / key / arm / "usage.json")
            value["usage"] = {k: usage[k] for k in ("dispatch_count", "dispatch_limit", "usage_complete",
                              "reported_token_totals", "estimated_cost_usd_without_cache_discount")}
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    exporters = {"panel": panel, "calibration": calibration, "coverage": coverage}
    cli.add_argument("kind", choices=exporters)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    print(json.dumps(exporters[args.kind](args.path), indent=2))
