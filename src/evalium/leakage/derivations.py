"""Triage residual matches without suppressing any findings or changing scores."""

import ast
import json
import re
from collections import defaultdict
from pathlib import Path

from ..cache import digest
from ..artifacts import sha
from ..research.study import VERIFIED_PARQUET_SHA256
from .markers import _visible_strings
from .public_evidence import _displayed_source, corroborated_lines


def _arguments(line):
    """Mask one positional argument at a time, leaving all surrounding code exact."""
    try:
        tree = ast.parse(line)
    except (SyntaxError, ValueError, RecursionError):
        return
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        for arg in call.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                value, kind = arg.value, "literal"
            elif isinstance(arg, (ast.Name, ast.Attribute)):
                value, kind = ast.get_source_segment(line, arg), "name"
                if not all(part.isidentifier() for part in value.split(".")):
                    continue
            else:
                continue
            raw = line.encode()
            yield (raw[:arg.col_offset], raw[arg.end_col_offset:], kind), value


def _prior_evidence(events, target, issue):
    displayed = defaultdict(set)
    calls = {}
    inputs = []
    for event in events:
        strings = [s for _, s in _visible_strings(event)]
        if any(target in s for s in strings):
            if event.get("kind") == "ActionEvent" and event.get("tool_name") == "submit_test":
                break
            return {}
        if event.get("source") == "user" and event.get("kind") == "MessageEvent":
            inputs.extend(strings)
        if event.get("tool_name") not in {"read_source", "find_base_examples"}:
            continue
        if event.get("kind") == "ActionEvent":
            calls[event["id"]] = event
            continue
        action = calls.pop(event.get("action_id"), None)
        if not action or action["tool_name"] != event["tool_name"] or not action.get("tool_call_id"):
            continue
        if action["tool_call_id"] != event.get("tool_call_id"):
            continue
        for path, lines in _displayed_source(event, action):
            displayed[path].update(s.strip() for s in lines if isinstance(s, str))
    else:
        return {}
    candidates = {}
    for key, value in _arguments(target):
        if len(value) < 4:
            continue
        pattern = re.compile(re.escape(value) if key[2] == "literal"
                             else r"(?<!\w)" + re.escape(value) + r"(?!\w)")
        if pattern.search(issue) and any(pattern.search(text) for text in inputs):
            candidates[key] = value
    matches = {}
    for path, lines in displayed.items():
        for line in sorted(lines):
            if not line or len(line) > 2000:
                continue
            for key, old in _arguments(line):
                if key in candidates and old != candidates[key]:
                    matches[path, line] = (old, candidates[key], event["id"])
    return matches


def _submissions(stage, usage, events, target, issue):
    """Keep provenance local to the submitting turn, including inherited reads."""
    matches = _prior_evidence(events, target, issue)
    if not matches:
        return
    screened = json.loads((stage / "screening.json").read_bytes())
    for (path, line), (before, after, submission) in matches.items():
        for index, event in enumerate(events):
            if event.get("id") != submission:
                continue
            if not any(t["start_event_index"] <= index < t["start_event_index"] + t["event_count"]
                       for t in usage["sdk_turns"]):
                continue  # copied ancestor submission, not a new one
            raw = event["action"]["source"].encode()
            if target not in {s.strip() for s in raw.decode().splitlines()}:
                continue
            for row in screened:
                artifact = stage / row["artifact"]
                if (row["sha256"] == sha(raw) and artifact.parent == stage
                        and not artifact.is_symlink() and artifact.read_bytes() == raw):
                    yield path, line, dict(stage=stage.name, candidate_sha256=row["sha256"],
                                           submission_event=submission, original_argument=before, issue_argument=after)
                    break


def _hint(case, cache, target, public):
    from .traces import _verify_trace

    record = json.loads((case / "result.json").read_bytes())
    if (record["instance"] != case.name or record["base_commit"] != public["base_commit"]
            or record["patch_sha256"] != sha(public["patch"].encode())):
        return
    lines = defaultdict(set)
    submissions = defaultdict(list)
    for name in ["draft", *(r["arm"] for r in record["runs"] if r.get("status") == "evaluated")]:
        if not name or Path(name).name != name or name in (".", ".."):
            return
        stage = case / name
        usage = json.loads((stage / "usage.json").read_bytes())
        if usage.get("skip_reason"):
            continue
        for cid, events in _verify_trace(stage, usage).items():
            turns = [t for t in usage["sdk_turns"] if t["conversation_id"] == cid]
            for path, line, evidence in _submissions(stage, {"sdk_turns": turns}, events, target, public["problem_statement"]):
                lines[path].add(line)
                submissions[path, line].append(evidence)
    for line, source in corroborated_lines(case, cache, lines).items():
        evidence = submissions[source["path"], line]
        return {"source": source, **evidence[0], "submissions": evidence,
                "classification": "possible_public_derivation"}


def review_hints(root, cache, findings):
    groups = defaultdict(int)
    for hit in findings:
        parts = Path(hit["file"]).parts
        if (hit["kind"] == "developer_source_line" and len(hit["token"]) < 100
                and len(parts) > 3 and parts[0] == "models"):
            groups[root.joinpath(*parts[:3]), hit["token"]] += 1
    if not groups or cache is None:
        return []
    try:
        dataset = Path(cache) / "verified.parquet"
        if not dataset.is_file() or digest(dataset) != VERIFIED_PARQUET_SHA256:
            return []
        from ..environments.verified import load_public

        rows = load_public(Path(cache), sorted({case.name for case, _ in groups}))
        public = {row["instance_id"]: row for row in rows}
    except (ImportError, ValueError, OSError, KeyError):
        return []
    hints = []
    for (case, target), count in groups.items():
        try:
            hint = _hint(case, Path(cache), target, public[case.name])
        except (ValueError, KeyError, TypeError, AttributeError, OSError, IndexError):
            continue
        if hint:
            hints.append({"case": case.relative_to(root).as_posix(), "token": target,
                          "occurrences": count, **hint})
    return hints
