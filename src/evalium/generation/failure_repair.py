"""Determine whether one remaining shared writer call has reliable repair evidence."""
import re

from ..evaluation import screening_verdict
from ..sandbox import failure_signature
from .tools.diagnostics import REPAIRABLE_NAMES

_SHAPE_ERRORS = {"invalid_test_count", "nonstandard_outcome"}
_FAILURES = {"assertion_failure", "error", "load_error"}
_STORAGE = re.compile(r"no such table|unknown table|relation .+ does not exist|undefined table", re.I)
_NO_PARENT = "ImportError: attempted relative import with no known parent package"
_MODULE = re.compile(r"ModuleNotFoundError: No module named '([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)'", re.ASCII)
_RESOURCE = re.compile(r"No such file or directory: ['\"]([A-Za-z0-9_.-]{1,96})['\"]")


def _repeatable(rows):
    if len(rows) != 2:
        return False
    first, second = rows
    status = first["status"]
    if status != second["status"] or first.get("test") != second.get("test"):
        return False
    if status == "passed":
        return True
    if status in _SHAPE_ERRORS:
        return failure_signature(first) == failure_signature(second)
    if status not in _FAILURES:
        return False
    signature = failure_signature(first)
    return signature[-1] is not None and signature == failure_signature(second)


def _last_line(row):
    return (row.get("detail") or "").rstrip().rpartition("\n")[2]


def _kind(row):
    status = row["status"]
    exc = row.get("exception")
    if status == "invalid_test_count":
        return "discovery"
    if status == "nonstandard_outcome":
        return "lifecycle"
    if status == "assertion_failure":
        return "assertion"
    if exc in {"SyntaxError", "IndentationError", "TabError"}:
        return "syntax"
    if exc in {"NameError", "UnboundLocalError"}:
        return "missing_binding"
    if status == "load_error" and exc == "ImportError" and _last_line(row) == _NO_PARENT:
        return "relative_import"
    if exc in {"ImportError", "ModuleNotFoundError"}:
        return "import"
    if exc == "FileNotFoundError":
        return "file"
    if exc in {"AttributeError", "TypeError"}:
        return "call_contract"
    if _STORAGE.search(_last_line(row)):
        return "storage"
    return "runtime"


def repair_evidence(draft):
    """Avoid exposing raw exception text or observed assertion values as an oracle."""
    rows = draft["observations"]
    if len(rows) != 4 or draft["behavioral_candidate"]:
        return None
    base, head = ([r for r in rows if r["revision"] == side] for side in ("base", "head"))
    if any(r.get("exception") in {"MemoryError", "TimeoutError", "ConnectionError", "PermissionError"}
           for r in rows):
        return None
    if not _repeatable(base) or not _repeatable(head):
        return None
    verdict = screening_verdict(draft)
    if verdict in {"inconsistent_replays", "infrastructure_failure"}:
        return None
    if verdict == "passes_on_both":
        return {"kind": "passes_both", "verdict": verdict}
    group = head if head[0]["status"] != "passed" else base
    first = group[0]
    kind = _kind(first)
    if group is base and kind in {"call_contract", "runtime", "assertion"}:
        kind = "attribution"
    evidence = {key: first[key] for key in ("revision", "status", "test_line", "exception") if first.get(key)}
    if kind == "assertion":
        operands = first.get("assertion_operands")
        if operands and operands == group[1].get("assertion_operands"):
            left, right = operands.get("left_type"), operands.get("right_type")
            if left and right and left != right:
                kind = "assertion_types"
                evidence["operand_types"] = [left, right]
    if kind == "import" and first.get("exception") == "ModuleNotFoundError":
        module = _MODULE.fullmatch(_last_line(first))
        if module and len(module[1]) <= 120:
            evidence["missing"] = module[1]
    pattern = _RESOURCE if kind == "file" else REPAIRABLE_NAMES.get(first.get("exception"))
    if pattern and (match := pattern.search(first.get("detail") or "")) and len(match[1]) <= 120:
        evidence["missing"] = match[1]
    return {"kind": kind, "verdict": verdict, **evidence}
