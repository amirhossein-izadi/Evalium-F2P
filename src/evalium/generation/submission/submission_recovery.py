"""Recognize one split submit_test in a single normalized OpenHands reply."""
import json


from ...artifacts import sha
from ..tools.submission import SubmitTest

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


def recover_description(arguments):
    """Salvage a single test file only when its description is absent or short.

    The annotation identifies a syntax site, without claiming an oracle or
    attributing an explanation to the writer. The SDK still validates the action.
    """
    from ...scoring.assertion_profile import assertion_profile

    try:
        fields = json.loads(arguments, object_pairs_hook=_unique_fields)
        if not isinstance(fields, dict) or not fields.keys() <= _FIELDS:
            return None
        source, original = fields["source"], fields.get("behavior", "")
        if (not isinstance(original, str) or len(original) >= 10
                or not isinstance(source, str) or not 0 < len(source) <= 10000):
            return None
        compile(source, "<submission>", "exec", dont_inherit=True)
        profile = assertion_profile(source, require_operand=True)
        sites = profile.get("recognized_sites")
        if not sites:
            return None
        first = sites[0]
        metadata = sha(json.dumps(fields.get("behavior")).encode())
        label = (f"[Automatic source index, no writer rationale, {metadata}] {first['form']} "
                 f"at line {first['line_in_excerpt']}")
        action = SubmitTest(source=source, behavior=label)
        normalized = json.dumps({**fields, "behavior": label}, ensure_ascii=False)
        return normalized, {
            "kind": "source_index",
            "original_behavior": fields.get("behavior"),
            "source_sha256": sha(action.source.encode()),
            "arguments_sha256": sha(normalized.encode()),
        }
    except (KeyError, SyntaxError, ValueError, RecursionError, OverflowError):
        return None


def recover_single_description(message):
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].name != "submit_test" or not calls[0].id:
        return message, None
    result = recover_description(calls[0].arguments)
    if not result:
        return message, None
    arguments, record = result
    call = calls[0].model_copy(update={"arguments": arguments})
    return message.model_copy(update={"tool_calls": [call]}), record
