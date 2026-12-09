"""Rebuild the post-freeze issue audit and SWT inputs for the qualified SymPy cohort."""

import argparse
import ast
from itertools import product
import json
from pathlib import Path
from textwrap import indent
import tomllib

from evalium.case import sha
from evalium.study import read_frozen
from evalium.verified import DATASET_REVISION, load_public

HERE = Path(__file__).resolve().parent


def swt_patch(source, review):
    """SymPy's native collector needs a module-level test. Preserve the frozen assertions."""
    tree = ast.parse(source)
    case, = (node for node in tree.body if isinstance(node, ast.ClassDef))
    test, = (node.name for node in case.body if isinstance(node, ast.FunctionDef)
             and node.name.startswith("test_"))
    wrapper = ("\n\ndef test_evalium_frozen_regression():\n" + indent(source.rstrip(), "    ")
               + f'\n    {case.name}("{test}").debug()\n')
    path = review["native_module"]
    tail = review["base_module_tail"]
    start = review["base_module_lines"] - len(tail) + 1
    lines = wrapper.splitlines()
    header = [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}",
              f"@@ -{start},{len(tail)} +{start},{len(tail) + len(lines)} @@"]
    return "\n".join(header + [" " + line for line in tail] + ["+" + line for line in lines]) + "\n"


def max_counterexample(source, issue):
    # Read the expectation from the actual assertion and the example from the actual issue.
    expected, = (call.args[1].value for call in ast.walk(ast.parse(source))
                 if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                 and call.func.attr == "assertEqual" and len(call.args) == 2
                 and isinstance(call.args[1], ast.Constant)
                 and str(call.args[1].value).startswith("Max["))
    example = issue.split("expect the output `'", 1)[1].split("'`", 1)[0]
    return {"issue_example": example, "assertion_expected": expected,
            "assertion_accepts_issue_example": example == expected}


def audit(frozen, cache):
    study = tomllib.loads((HERE / "verified.toml").read_text())
    reviews = json.loads((HERE / "frozen-spec-reviews.json").read_text())
    tasks = {row["instance_id"]: row for row in load_public(cache, study["instances"])}
    model, = (row["model"] for row in study["models"])
    arms = ("baseline", "guided", "judge")
    assigned = set(product(tasks, arms))
    rows = read_frozen(frozen)
    if len(rows) != len(assigned) or {(r["instance"], r["arm"]) for r in rows} != assigned:
        raise ValueError("Expected exactly one qualified freeze per assigned instance and arm")
    audit_rows = []
    predictions = {arm: [] for arm in arms}
    for row in sorted(rows, key=lambda r: (r["instance"], r["arm"])):
        ident, arm = row["instance"], row["arm"]
        task, review = tasks[ident], reviews[ident]
        source = (frozen / row["candidate"]).read_text()
        report = json.loads((frozen / row["report"]).read_bytes())
        issue = task["problem_statement"]
        if (row["model"] != model or report["dataset_revision"] != DATASET_REVISION
                or report["base_commit"] != task["base_commit"]
                or report["patch_sha256"] != sha(task["patch"].encode())
                or sha(issue.encode()) != review["issue_sha256"]):
            raise ValueError(f"Study provenance mismatch for {ident}")
        tag = review["reviews"][row["candidate_sha256"]]
        score = report["score"]
        patch = swt_patch(source, review)
        predictions[arm].append({"instance_id": ident, "model_name_or_path": "evalium-" + arm,
                                 "model_patch": patch})
        outcome = {"instance": ident, "arm": arm, "candidate_sha256": row["candidate_sha256"],
                   "report_sha256": row["report_sha256"], "issue_sha256": review["issue_sha256"],
                   "swt_patch_sha256": sha(patch.encode()), "local_f2p": score["behavioral_candidate"],
                   "p2p_passed": score["p2p"]["passed"], "issue_only_review": tag}
        if ident == "sympy__sympy-15345":
            outcome["literal_counterexample"] = max_counterexample(source, issue)
        panel = json.loads((HERE / "results" / f"{ident}.json").read_text())
        judged = panel["generated"][arm]
        if (panel["instance"] != ident or panel["base_commit"] != report["base_commit"]
                or judged["candidate_sha256"] != row["candidate_sha256"]
                or panel["status"] != "complete"):
            raise ValueError(f"Panel provenance mismatch for {ident}/{arm}")
        counts = judged["partial_fix_score"]
        if not counts["total"] or not judged["reference_eligible"]:
            raise ValueError(f"Unqualified panel result for {ident}/{arm}")
        outcome["partial_fix_score"] = counts
        outcome["all_panel_requirements_met"] = (
            judged["accepts_controls"] and counts["rejected"] == counts["total"]
        )
        audit_rows.append(outcome)
    totals = {arm: {"assigned_prs": len(tasks),
                    "local_f2p_and_p2p": sum(r["local_f2p"] and r["p2p_passed"]
                                             for r in audit_rows if r["arm"] == arm),
                    "all_panel_requirements_met": sum(r["all_panel_requirements_met"]
                                                      for r in audit_rows if r["arm"] == arm),
                    "issue_only_rating_ge_3": sum(r["issue_only_review"]["rating"] >= 3
                                                 for r in audit_rows if r["arm"] == arm)}
              for arm in arms}
    return {"freeze": "qualified recovery", "model": model, "by_arm": totals,
            "unique_candidate_hashes": len({r["candidate_sha256"] for r in audit_rows}),
            "method": "Post-hoc assistant inspection using STCG's ordinal scale. No independent judge votes.",
            "swt": {"resolved": None, "coverage_delta_pred": None,
                    "status": "upstream_replay_required",
                    "reason": "The freeze lacks upstream suite transition sets and six line-count traces."},
            "published_human_test_ratings": {i: reviews[i]["stcg_original"] for i in sorted(tasks)},
            "rows": audit_rows}, predictions


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".evalium-cache"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result, predictions = audit(args.frozen, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    for arm, rows in predictions.items():
        (args.output / f"{arm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
