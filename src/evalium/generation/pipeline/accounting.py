"""Count a shared model call once physically and once per path against its ceiling."""
import json

from ...artifacts import sha, write_json


def charges(usage, inherited):
    count = usage["dispatch_count"]
    if not 0 <= inherited <= count <= usage["dispatch_limit"]:
        raise ValueError("Invalid inherited dispatch count")
    result = {"inherited": inherited, "physical": count - inherited, "logical": count}
    # Never align partial responses by position. A timeout may leave a hole.
    calls = usage["calls"]
    totals = None
    if len(calls) == count and usage["usage_complete"]:
        totals = {key: sum(call[key] for call in calls[inherited:]) for key in usage["reported_token_totals"]}
    return {**result, "physical_tokens": totals}


def evidence_digests(stage):
    # Score and selection arrive after generation. Bind only immutable evidence here.
    names = ("usage", "handoff", "base-usage", "previews", "screening", "draft-quality", "protocol")
    paths = (stage / f"{name}.json" for name in names)
    return {path.name: sha(path.read_bytes()) for path in paths if path.is_file()}


def record_stage(stage, receipt, entry, inherited=0):
    path = stage / "usage.json"
    usage = json.loads(path.read_bytes())
    summary = charges(usage, inherited)
    if inherited:
        usage["inherited_dispatches"] = inherited
        write_json(path, usage)
    entry.setdefault("stages", {})[stage.name] = {**summary, "evidence": evidence_digests(stage)}
    receipt["logical_dispatches"] += summary["logical"]
    receipt["physical_dispatches"] += summary["physical"]
