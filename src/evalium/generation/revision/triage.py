"""Separate runtime repair evidence from candidate acceptance and scored coverage."""

from ...scoring.coverage import stable_coverage
from ...scoring.evaluation import screening_verdict
from ..prompts.rendering import writer_triage_guidance


def writer_triage(attempt, *, coverage_visible):
    verdict = screening_verdict(attempt)
    if verdict not in {"passes_on_both", "fails_on_fixed_revision"}:
        return None
    heads = [row for row in attempt["observations"] if row["revision"] == "head"]
    first = heads[0]
    status = first["status"]
    result = {"status": status}
    kind = "pass_on_both" if verdict == "passes_on_both" else "head_runtime_failure"
    if status == "assertion_failure":
        kind = "assertion_on_head"
        operands = first.get("assertion_operands")
        if operands and all(row.get("assertion_operands") == operands and
                            row.get("test_line") == first.get("test_line") for row in heads):
            result["assertion_operands"] = operands
            if operands["left_type"] != operands["right_type"]:
                kind = "different_operand_types"
    if status != "passed":
        result.update({key: first[key] for key in ("test_line", "exception") if key in first})
    if coverage_visible and status in {"passed", "assertion_failure"}:
        scope = [row for row in heads if row.get("test_body_coverage_measured") is True]
        lines = stable_coverage(scope, "test_body_changed_lines", status=status) if len(scope) == len(heads) else None
        if lines is not None:
            eligible = sum(len(row["eligible"]) for row in lines.values())
            reached = sum(len(row["hit"]) for row in lines.values())
            result["diagnostic_body_changed_lines"] = {"stable_hits": reached, "eligible": eligible}
            if status == "passed" and eligible:
                kind = "pass_on_both_reaches_change" if reached else "pass_on_both_misses_change"
    return {**result, "kind": kind, "guidance": writer_triage_guidance(kind)}
