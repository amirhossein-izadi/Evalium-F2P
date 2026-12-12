"""Compare manual and automatic panels without counting duplicate test bodies twice."""

from collections import defaultdict


def _rows(report):
    rows = {}
    for row in report["candidates"]:
        key = row["candidate"], row["candidate_sha256"]
        if key in rows:
            raise ValueError("Duplicate frozen candidate identity")
        rows[key] = row
    return rows


def _evidence(report, row, role):
    if row.get("reference_eligible", True) is not True:
        return None
    outcomes = [row["variants"].get(v["id"], {}).get("outcome") if v["status"] == "calibrated" else None
                for v in report["variants"] if v["role"] == role]
    if "rejected" in outcomes:
        return True
    return False if outcomes and all(value == "accepted" for value in outcomes) else None


def _agreement(left, right):
    return {"manual": left, "automatic": right,
            "agrees": left == right if left is not None and right is not None else None}


def _collapse(copies, label):
    # If any copy is missing or inconsistent, the unique test is unmeasured.
    pairs = {(row[label]["manual"], row[label]["automatic"]) for row in copies}
    if len(pairs) != 1:
        return {**_agreement(None, None), "conflicting_copies": True}
    return _agreement(*pairs.pop())


def comparison(manual, automatic):
    """Keep paired rows for inspection. Summaries use distinct candidate content."""
    for key in ("instance", "base_commit", "production_patch_sha256", "image_id"):
        if manual[key] != automatic[key]:
            raise ValueError(f"Panels differ in {key}")
    manual_rows, automatic_rows = _rows(manual), _rows(automatic)
    if manual_rows.keys() != automatic_rows.keys():
        raise ValueError("Panels must evaluate identical frozen candidate rows")
    result = {"instance": manual["instance"], "manual_status": manual["status"],
              "automatic_status": automatic["status"], "manual_panel_sha256": manual["panel_sha256"],
              "automatic_panel_sha256": automatic["panel_sha256"], "candidate_comparisons": [],
              "unit": "distinct_candidate_sha256", "distinct_candidates": []}
    grouped = defaultdict(list)
    roles = {"detects_partial": "partial_fix", "rejects_control": "accepted_control"}
    for key, left in manual_rows.items():
        right = automatic_rows[key]
        if left.get("report_sha256") != right.get("report_sha256"):
            raise ValueError("Panels reference different frozen reports")
        row = {"candidate": key[0], "candidate_sha256": key[1],
               "validation_profiles": {"manual": left.get("validation_profile"),
                                       "automatic": right.get("validation_profile")}}
        for label, role in roles.items():
            row[label] = _agreement(_evidence(manual, left, role), _evidence(automatic, right, role))
        row["joint_validation"] = _agreement(*[
            (candidate.get("validation_profile") or {}).get("joint_validation") for candidate in (left, right)
        ])
        result["candidate_comparisons"].append(row)
        grouped[key[1]].append(row)
    labels = (*roles, "joint_validation")
    for digest, copies in sorted(grouped.items()):
        result["distinct_candidates"].append({"candidate_sha256": digest, "copies": len(copies),
                                              **{label: _collapse(copies, label) for label in labels}})
    for label in labels:
        decisions = [row[label]["agrees"] for row in result["distinct_candidates"]]
        result[label] = {"agreements": decisions.count(True), "disagreements": decisions.count(False),
                         "unmeasured": decisions.count(None)}
    return result
