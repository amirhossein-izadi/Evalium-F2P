"""Rebuild composed tests from a frozen draft and an actual revision turn."""
import ast

from ..artifacts import sha
from ..generation.revision.scenario import extend_scenario, preservation_candidate, supports_extension


def scenario_origin(data, row, protocol, sources, line):
    """Only attribute a unique, verbatim line inside a reconstructed scenario."""
    if "scenario_extension" in row:
        evidence = row["scenario_extension"]
        draft, revision = evidence["draft_sha256"], evidence["submission_sha256"]
    else:
        draft, revision = row["preserved_from"]
    inputs = (draft, revision)
    if draft != protocol["draft_sha256"] or extend_scenario(*(sources[k] for k in inputs)) != data:
        raise ValueError("Unverified scenario sources")
    # A truncated developer marker can match more than one statement.
    number, = [i for i, text in enumerate(data.decode().splitlines(), 1) if line[:100] in text]
    method, = ast.parse(data).body[-1].body
    origin, = [i for i, helper in enumerate(method.body[:2])
               if helper.lineno < number <= helper.end_lineno]
    if (data.decode().splitlines()[number - 1].strip() != line
            or line not in {s.strip() for s in sources[inputs[origin]].splitlines()}):
        raise ValueError("Unattributed scenario line")
    return inputs, origin


def verify_preservation(stage, entries):
    expected = preservation_candidate(stage, entries[:2])
    if expected is None:
        if len(entries) > 2:
            raise ValueError("Unexpected preservation candidate")
        return
    draft, revision, combined = entries
    if (combined.get("preserved_from") != [draft["sha256"], revision["sha256"]]
            or combined["behavior"] != revision["behavior"] or combined["artifact"] != "candidate-3.py"
            or combined["sha256"] != sha(expected) or (stage / "candidate-3.py").read_bytes() != expected):
        raise ValueError("Invalid preservation candidate")


def verify_extension(stage, protocol, entries, turns, traces):
    anchor = entries[0]
    draft = (stage / anchor["artifact"]).read_bytes()
    if sha(draft) != anchor["sha256"] or anchor["sha256"] != protocol["draft_sha256"]:
        raise ValueError("Invalid scenario anchor")
    if not anchor["behavioral_candidate"] or not supports_extension(draft):
        if any("scenario_extension" in row for row in entries):
            raise ValueError("Unexpected scenario extension")
        return
    if len(entries) == 1:
        return
    _, row = entries
    evidence = row["scenario_extension"]
    for turn in turns:
        start = turn["start_event_index"]
        events = traces[turn["conversation_id"]][start:start + turn["event_count"]]
        for event in events:
            if event["kind"] != "ActionEvent" or event.get("tool_name") != "submit_test":
                continue
            action = event.get("action") or {}
            source = action.get("source")
            if not isinstance(source, str) or action.get("behavior") != row["behavior"]:
                continue
            if evidence != {"draft_sha256": sha(draft), "submission_sha256": sha(source.encode())}:
                continue
            try:
                candidate = extend_scenario(draft, source.encode())
            except (SyntaxError, RecursionError) as exc:
                raise ValueError("Invalid scenario submission") from exc
            if candidate == (stage / row["artifact"]).read_bytes() and sha(candidate) == row["sha256"]:
                return
    raise ValueError("Scenario extension does not match the recorded submission")
