"""Offline, diagnostic-only review of generated tests in one frozen cohort.

    python -m evalium.experiment.candidate_audit PATH_TO_FROZEN

Inspired by SLIT's use of runtime evidence and TDFlow's manual review of
shortcuts. Signals are review prompts, not labels. No candidate is imported,
no developer data is loaded, and original scores are never replaced.
"""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from ..artifacts import sha
from ..scoring.coverage import stable_coverage
from ..scoring.evaluation import checked_reference
from ..scoring.oracles import neutralize
from ..execution.sandbox import reference_verdict
from ..research.freeze import read_frozen


def _test_body(source, test):
    """Restrict syntax signals to the recorded method, excluding nested helpers."""
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, UnicodeError):
        return None
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    matches = [node for node in ast.walk(tree)
               if isinstance(node, functions) and node.name == test.split(".")[-1]]
    if len(matches) != 1:
        return None
    nodes, queue = [], list(matches[0].body)
    while queue:
        node = queue.pop()
        if not isinstance(node, (*functions, ast.Lambda, ast.ClassDef)):
            nodes.append(node)
            queue.extend(ast.iter_child_nodes(node))
    return nodes


def _signals(nodes, site):
    """Highlight syntax that could bypass the behavior. Presence does not imply execution."""
    signals = []
    for node in nodes:
        kind = None
        if isinstance(node, ast.ExceptHandler) and all(
                isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Return) and stmt.value is None
                for stmt in node.body):
            kind = "exception_suppressed"
        elif isinstance(node, ast.Return) and node.value is None and site and node.lineno < site:
            kind = "return_before_failure_site"
        elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant):
            kind = "literal_assertion"
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in {"inspect.getsource", "inspect.getsourcelines", "inspect.getsourcefile"}:
                kind = "source_introspection"
            elif name in {"self.skipTest", "pytest.skip", "pytest.xfail"}:
                kind = "skip_or_xfail"
            elif name in {"self.fail", "pytest.fail"} and site == node.lineno:
                kind = "explicit_failure"
            elif name in {"self.assertTrue", "self.assertFalse"} and node.args and isinstance(node.args[0], ast.Constant):
                kind = "literal_assertion"
        # Keep a line pointer instead of source or traceback content.
        if kind:
            signals.append({"kind": kind, "line": node.lineno, "at_base_failure": site == node.lineno})
    return sorted(signals, key=lambda item: (item["line"], item["kind"]))


def _reach(heads):
    metric = "test_body_changed_lines"
    files = stable_coverage(heads, metric)
    if files is None:
        return {"status": "unmeasured"}
    eligible = sum(len(row["eligible"]) for row in files.values())
    common = sum(len(row["hit"]) for row in files.values())
    if not eligible:
        status = "no_executable_targets"
    elif common:
        status = "stable_hit"
    elif any(row["hit"] for head in heads for row in head[metric].values()):
        status = "intermittent_hit"
    else:
        status = "no_hit"
    return {"status": status, "eligible": eligible, "stable_hits": common}


def _oracle_effect(source, score, site, test):
    """Recheck the stored intervention using the same failure identity as the scorer."""
    audit = score.get("assertion_audit") or {}
    observations = audit.get("observations")
    if not observations:
        return "unmeasured"
    # The outer call site remains the replay identity for nested scenarios.
    sites = {row.get("assertion_line", row.get("test_line"))
             for row in score["observations"] if row["revision"] == "base"}
    line = audit["line"]
    removed = neutralize(source, line) if site and type(line) is int and line > 0 and sites == {line} else None
    if (not removed or audit["check"] != removed[1]
            or audit["candidate_sha256"] != sha(source) or audit["diagnostic_sha256"] != sha(removed[0])
            or [o["revision"] for o in observations] != ["base", "head"] * 2):
        raise ValueError("Assertion intervention does not match frozen evidence")
    if any(o.get("test") != test for o in observations):
        return "inconclusive"
    if all(o["status"] == "passed" for o in observations):
        return "flip_removed"
    if reference_verdict(observations, None)["behavioral_candidate"]:
        return "flip_persists"
    return "inconclusive"


def _diagnose(source, score):
    if not score or not score.get("observations") or not score.get("p2p"):
        return {"status": "missing_execution"}
    observations = score["observations"]
    panel = score["p2p"]
    if "baseline" not in panel or "with_candidate" not in panel:
        return {"status": "missing_panel_evidence"}
    evidence = checked_reference(observations, panel, None)
    tests = {row.get("test") for row in observations}
    if len(tests) != 1 or not all(tests):
        return {"status": "unresolved_test_identity"}
    test, = tests
    nodes = _test_body(source, test)
    if nodes is None:
        return {"status": "unresolved_test_source"}
    heads = [r for r in observations if r["revision"] == "head"]
    base = next(r for r in observations if r["revision"] == "base")
    site = base.get("test_line") if evidence["stable_flip"] else None
    if site is not None and (type(site) is not int or site < 1 or site > len(source.splitlines())):
        raise ValueError("Recorded failure location outside frozen candidate")
    # Historical verdicts may use different attribution rules. Report differences,
    # including missing historical fields, without retroactive rescoring.
    fields = ("raw_flip", "stable_flip", "behavioral_candidate", "failure_kind")
    return {
        "status": "observed",
        "current_evidence": {key: evidence[key] for key in fields},
        "stored_disagreements": [key for key in fields if key in score and score[key] != evidence[key]],
        "missing_stored_fields": [key for key in fields if key not in score],
        "p2p": panel["passed"],
        "base_failure_line": site,
        "without_failing_check": _oracle_effect(source, score, site, test),
        "test_body_reach": _reach(heads),
        "review_signals": _signals(nodes, site),
    }


def audit_candidates(frozen: Path, *, expected_freeze_sha256=None):
    """One row per assigned frozen entry. Counts include duplicates across arms."""
    manifest = frozen / "freeze.json"
    digest = sha(manifest.read_bytes())
    if expected_freeze_sha256 is not None and digest != expected_freeze_sha256:
        raise ValueError("Unexpected freeze digest")
    entries = read_frozen(frozen)
    rows = []
    for entry in entries:
        candidate = (frozen / entry["candidate"]).read_bytes()
        raw = (frozen / entry["report"]).read_bytes()
        if sha(candidate) != entry["candidate_sha256"] or sha(raw) != entry["report_sha256"]:
            raise ValueError("Candidate evidence changed during audit")
        rows.append({
            "instance": entry["instance"], "model": entry["model"],
            "arm": entry.get("arm", "guided" if entry["guided"] else "baseline"),
            "candidate_sha256": entry["candidate_sha256"], "report_sha256": entry["report_sha256"],
            **_diagnose(candidate, json.loads(raw).get("score")),
        })
    if sha(manifest.read_bytes()) != digest:
        raise ValueError("Freeze changed during audit")
    return {
        "protocol": "frozen-candidate-audit-v1", "freeze_sha256": digest,
        "scope": "diagnostic_only", "frozen_entries": len(rows),
        "distinct_instance_sources": len({(row["instance"], row["candidate_sha256"]) for row in rows}),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "signal_counts_by_entry": dict(Counter(
            kind for row in rows for kind in sorted({s["kind"] for s in row.get("review_signals", [])})
        )),
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--expected-freeze-sha256")
    args = parser.parse_args(argv)
    try:
        report = audit_candidates(args.frozen, expected_freeze_sha256=args.expected_freeze_sha256)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
