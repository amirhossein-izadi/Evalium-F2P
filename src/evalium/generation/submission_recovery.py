"""Recognize one split submit_test in a single normalized OpenHands reply."""
import json


from ..case import sha
from .tools.submission import SubmitTest

_FIELDS = {"source", "behavior", "security_risk", "summary"}


def _unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def recover_submission(message):
    """Leave complete calls, ambiguous splits and other tool batches to the SDK."""
    calls = message.tool_calls or []
    if not 2 <= len(calls) <= len(_FIELDS) or any(c.name != "submit_test" for c in calls):
        return message, None
    if (not all(c.id for c in calls) or len({c.id for c in calls}) != len(calls)
            or len({c.origin for c in calls}) != 1):
        return message, None
    merged = {}
    fragments = []
    try:
        for call in calls:
            fields = json.loads(call.arguments, object_pairs_hook=_unique_fields)
            if (not isinstance(fields, dict) or not fields or not fields.keys() <= _FIELDS
                    or fields.keys() & merged.keys() or {"source", "behavior"} <= fields.keys()
                    or any(not isinstance(value, str) or not value.strip() for value in fields.values())):
                return message, None
            if "source" in fields:
                primary = call
            merged.update(fields)
            fragments.append({"keys": sorted(fields), "arguments_sha256": sha(call.arguments.encode())})
        if not {"source", "behavior"} <= merged.keys():
            return message, None
        # Keep SDK metadata on the call for its usual validation and risk handling.
        action = SubmitTest(source=merged["source"], behavior=merged["behavior"])
        arguments = json.dumps(merged, ensure_ascii=False)
        record = {"fragments": fragments, "source_sha256": sha(action.source.encode()),
                  "behavior_sha256": sha(action.behavior.encode()), "arguments_sha256": sha(arguments.encode())}
    except (ValueError, RecursionError):
        return message, None
    single = primary.model_copy(update={"arguments": arguments})
    return message.model_copy(update={"tool_calls": [single]}), record


def _complete(call):
    try:
        args = json.loads(call.arguments, object_pairs_hook=_unique_fields)
        if not isinstance(args, dict) or not args.keys() <= _FIELDS:
            return False
        SubmitTest(source=args["source"], behavior=args["behavior"])
        return True
    except (KeyError, ValueError, RecursionError):
        return False


def limit_submissions(message):
    """Preserve the first complete proposal and all unrelated tool actions.

    Apply only after unambiguous fragment recovery. Never rank by test outcome
    or execute later alternatives. A malformed batch keeps a single SDK error.
    """
    calls = message.tool_calls or []
    submissions = [call for call in calls if call.name == "submit_test"]
    if len(submissions) < 2:
        return message, None
    selected = next((i for i, call in enumerate(submissions) if _complete(call)), 0)
    keep = submissions[selected]
    kept = [call for call in calls if call.name != "submit_test" or call is keep]
    digests = [sha(call.arguments.encode()) for call in submissions]
    return message.model_copy(update={"tool_calls": kept}), {
        "kind": "single_submission", "selected": selected,
        "returned": digests, "arguments_sha256": digests[selected],
    }
