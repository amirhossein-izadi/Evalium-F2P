"""Locate repeatable single-sided branch coverage for optional joint repair."""

from ...scoring.coverage import stable_coverage
from .branch_contract import choose_branch


def _exits(row, status):
    """Use only identical, repeated HEAD observations scoped to the test body."""
    heads = [o for o in row["observations"] if o["revision"] == "head"]
    if len(heads) != 2 or any(o.get("test_body_coverage_measured") is not True for o in heads):
        return {}
    metric = "test_body_changed_branches"
    counts = stable_coverage(heads, metric, status=status)
    if not counts:
        return {}
    result = {}
    for path, data in counts.items():
        for line, dest in data["eligible"]:
            result.setdefault((path, line), set()).add(dest)
    exits = {}
    for (path, line), destinations in result.items():
        if len(destinations) != 2:
            continue
        hits = [{dest for start, dest in o[metric][path]["hit"] if start == line} for o in heads]
        if hits[0] == hits[1]:
            exits[path, line] = destinations, hits[0]
    return exits


def branch_control(step, target, events):
    """Suggest one complementary case. Passing does not prove an oracle."""
    if step.get("retry_invalid") or step.get("progress", {}).get("empty_test"):
        return None
    kind = "passes_both" if step.get("progress", {}).get("restore") else step["evidence"]["kind"]
    if kind == "passes_both":
        status = "passed"
    elif kind in {"assertion", "assertion_types"} and step.get("observable"):
        status = "assertion_failure"
    else:
        return None
    exits = {key: value for key, value in _exits(target, status).items() if len(value[1]) == 1}
    if exits and (selection := choose_branch(events, exits)):
        (path, line), terms = selection
        options, hits = exits[path, line]
        return dict(path=path, line=line, taken=next(iter(hits)), other=next(iter(options - hits)),
                    source=target["sha256"], passed=status == "passed", issue_terms=terms)
    return None


def branch_result(control, selected):
    """A reach diagnostic only. A covered exit need not have a useful assertion."""
    if not selected["behavioral_candidate"]:
        return "unmeasured"
    key = control["path"], control["line"]
    options, hits = _exits(selected, "passed").get(key, (set(), set()))
    if options != {control["taken"], control["other"]}:
        return "unmeasured"
    if control["taken"] not in hits:
        return "lost" if hits else "neither"
    return "both" if hits == options else "original_only"


def branch_guidance(control, rules):
    def location(line):
        return f"L{line}" if line > 0 else "exit"

    rule = "opposite" if control["passed"] else "failed_case"
    return rules[rule].format(line=control["line"], taken=location(control["taken"]),
                              other=location(control["other"]), path=control["path"])
