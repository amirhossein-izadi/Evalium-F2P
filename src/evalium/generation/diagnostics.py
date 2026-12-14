"""Record trace citations for operational failures without copying provider payloads."""
import json
import re
from uuid import UUID

INTERRUPTED_FORKS = frozenset({"model_timeout", "provider_unavailable"})


def interrupted_fork(stage):
    """Require a matching dispatch ledger before recording an infrastructure miss."""
    record = json.loads((stage / "arm-error.json").read_bytes())
    usage = json.loads((stage / "usage.json").read_bytes())
    count = usage["dispatch_count"]
    if (record.get("arm") != stage.name or record.get("status") not in INTERRUPTED_FORKS
            or type(count) is not int or not 0 <= count <= usage.get("dispatch_limit", count)
            or type(record.get("dispatch_count")) is not int or count != record["dispatch_count"]):
        raise ValueError("Inconsistent interrupted fork evidence")
    if count == 0:
        reviewer = json.loads((stage / "reviewer" / "usage.json").read_bytes())
        if type(reviewer.get("dispatch_count")) is not int or reviewer["dispatch_count"] != 1:
            raise ValueError("Missing reviewer dispatch evidence")
    return record["status"]


_CODES = {
    "LLMTimeoutError": "provider_timeout",
    "LLMRateLimitError": "rate_limit",
    "LLMAuthenticationError": "authentication",
    "LLMContextWindowExceededError": "context_window",
    "LLMContextWindowTooSmallError": "context_window",
    "MaxIterationsReached": "iteration_limit",
    "LLMServiceUnavailableError": "provider_unavailable",
}
_DURATION = re.compile(r"timed out after ([0-9]{1,6}(?:\.[0-9]+)?) seconds?\b", re.I)


def error_citation(event):
    """Allowlist the event identity and measured duration. Never export raw detail."""
    code = event.get("code")
    result = {"category": _CODES.get(code, "other_conversation_error")}
    if code in _CODES:
        result["code"] = code
    try:
        result["event_id"] = str(UUID(str(event.get("id"))))
    except ValueError:
        pass
    if code == "LLMTimeoutError" and (match := _DURATION.search(str(event.get("detail")))):
        result["reported_timeout_seconds"] = float(match[1])
    return result


def stage_failures(directory, stages):
    """Use only this stage's own turns. A fork can share the draft trajectory."""
    failures = {}
    for stage in stages:
        path = directory / stage / "usage.json"
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            continue
        try:
            usage = json.loads(path.read_bytes())
            turns = usage.get("sdk_turns", [])
            for turn in reversed(turns):
                citation = turn.get("last_conversation_error")
                if not citation and not turn.get("model_timeout"):
                    continue
                citation = citation or {}
                entry = error_citation({"code": citation.get("code"), "id": citation.get("event_id")})
                if turn.get("model_timeout"):
                    entry["category"] = "provider_timeout"
                seconds = citation.get("reported_timeout_seconds")
                if entry["category"] == "provider_timeout" and type(seconds) in (int, float) and 0 < seconds < 1e6:
                    entry["reported_timeout_seconds"] = seconds
                if (type(usage["dispatch_count"]) is not int or type(usage["usage_complete"]) is not bool
                        or (usage.get("request_timeout_seconds") is not None
                            and type(usage["request_timeout_seconds"]) not in (int, float))):
                    raise ValueError("Invalid stage accounting")
                entry.update(dispatches=usage["dispatch_count"], usage_complete=usage["usage_complete"],
                             request_timeout_seconds=usage.get("request_timeout_seconds"))
                failures[stage] = entry
                break
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            failures[stage] = {"category": "unreadable_usage"}
    return failures
