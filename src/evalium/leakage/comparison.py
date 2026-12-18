"""Reconcile a shared investigation against persisted SDK events before marker review."""
import json

from ..artifacts import sha
from ..config.comparison import DesignComparison
from ..generation.design.instructions import writing_instruction
from ..generation.pipeline import comparison
from ..generation.prompts import draft_usage_guidance
from .draft_audit import _draft_context_errors, _draft_quality_errors
from .handoff import verify_handoff
from .previews import _verify_previews
from .recoveries import verify_recoveries
from .selection import verify_selection_replays
from .traces import _json, _verify_trace


def _digest(data):
    return sha(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())


def _stage(stage, plan_dir, cid, manifest, limit, parent, receipt):
    usage = _json(stage / "usage.json")
    count = usage["dispatch_count"]
    rows = usage["chat_dispatches"] + usage.get("responses_dispatches", [])
    runtime = manifest["runtime"]
    if (type(usage["dispatch_limit"]) is not int or usage["model"] != manifest["model"] or type(count) is not int or not 1 <= count <= limit
            or any(usage[k] != runtime[k] for k in ("writer_thinking", "reasoning_effort", "request_timeout_seconds"))
            or usage["input_token_limit_per_call"] != runtime["input_cap"]
            or usage["output_token_limit_per_call"] != runtime["output_cap"]
            or usage["dispatch_limit"] != limit or len(rows) != count
            or len(usage["input_token_estimates"]) != count):
        raise ValueError("Inconsistent comparison budget")
    traces = _verify_trace(stage, usage, trace_root=plan_dir)
    if set(traces) != {cid} or (stage / "arm-error.json").exists():
        raise ValueError("Mismatched conversation")
    events = traces[cid]
    state = _json(plan_dir / "trajectory" / cid / "base_state.json")
    if (_digest(state["agent"]["tools"]) != receipt["tools_sha256"]
            or events[:len(parent)] != parent
            or usage["sdk_turns"][0]["start_event_index"] != (len(parent) + 1 if parent else 2)):
        raise ValueError("Mismatched shared history or tools")
    verify_recoveries(usage, traces, single=True)
    _verify_previews(stage, usage["sdk_turns"], traces)
    first = next((row for row in rows if row.get("purpose") != "compaction"), None)
    if first is None or not first.get("tools_sha256") or not first.get("system_sha256"):
        raise ValueError("Missing request evidence")
    return usage, events, first


def _instruction(event, expected):
    if (event["kind"] != "MessageEvent" or event["source"] != "user"
            or [part.get("text") for part in event["llm_message"]["content"]] != [expected]):
        raise ValueError("Unexpected branch instruction")


def _verify_writer(case, study, receipt, parent, catalog, manifest, ids):
    stage, guided = case / "draft", case / "guided"
    entry = receipt["branches"][case.name]
    cid = entry["conversation"]
    plan = comparison.comparison_plan(study, case.name)
    prompts = comparison.comparison_prompts(plan, study.settings()["prompt_profile"])
    if cid in ids or _json(stage / "prompt-manifest.json") != prompts:
        raise ValueError("Reused conversation or conflicting writer settings")
    ids.add(cid)
    plan_dir = case.parent / "plan"
    limit = receipt["remaining"]
    usage, events, first = _stage(stage, plan_dir, cid, manifest, limit, parent, receipt)
    if (first["stable_tools"] is not True or any(first[k] != catalog[k] for k in ("tools_sha256", "system_sha256"))
            or entry["draft_dispatches_including_plan"] != receipt["shared_dispatches"] + usage["dispatch_count"]
            or (stage / "base-usage.json").read_bytes() != (plan_dir / "base-usage.json").read_bytes()):
        raise ValueError("Writer does not match the shared investigation")
    _instruction(events[len(parent)], writing_instruction(receipt["investigation"], plan.flags))
    if any(e["kind"] == "ActionEvent" and e["tool_name"] != "submit_test" for e in events[len(parent):]):
        raise ValueError("Out-of-phase writer action")
    if entry["status"] != "generated":
        raise ValueError("Incomplete design comparison branch")
    protocol = _json(guided / "protocol.json")
    revision = protocol["revision_conversation"]
    if (revision in ids or protocol["draft_conversation"] != cid or protocol["arm"] != "guided"
            or protocol["prompts"] != prompts or protocol["writer_interventions"] != list(plan.flags)
            or protocol["feedback_policy"] != study.settings()["feedback_policy"]
            or entry["anchor_sha256"] != protocol["draft_sha256"]
            or entry["first_sha256"] != _json(stage / "screening.json")[0]["sha256"]):
        raise ValueError("Inconsistent Guided lineage")
    ids.add(revision)
    _, revised, _ = _stage(guided, plan_dir, revision, manifest, study.calls_per_stage, events, receipt)
    _instruction(revised[len(events)], protocol["revision_prompt"])
    if (_draft_context_errors(case, ["guided"], expect_access=plan.access)
            or _draft_quality_errors(case, ["guided"], limit, draft_traces={cid: events},
                                     failure_repair=True, iterative=True, progress=True)):
        raise ValueError("Unverified draft or repair")
    _verify_submissions(stage, guided, events[len(parent):], revised[len(events):], protocol, manifest)


def _verify_submissions(stage, guided, written, revisions, protocol, manifest):
    def submitted(events):
        return [(sha(e["action"]["source"].encode()), e["action"]["behavior"]) for e in events
                if e["kind"] == "ActionEvent" and e["tool_name"] == "submit_test"]

    first = _json(stage / "screening.json")[0]
    if submitted(written)[:1] != [(first["sha256"], first["behavior"])]:
        raise ValueError("Unverified first draft")
    attempts = _json(guided / "screening.json")
    actions = submitted(revisions)
    for i, row in enumerate(attempts, 1):
        path = guided / f"candidate-{i}.py"
        if row["artifact"] != path.name or sha(path.read_bytes()) != row["sha256"]:
            raise ValueError("Unverified Guided candidate")
        if i > 1 and (row["sha256"], row["behavior"]) not in actions:
            raise ValueError("Missing Guided submission")
    if (guided / "selected.py").exists() or (guided / "report.json").exists():
        report = _json(guided / "report.json")
        if (report["generation"]["protocol"] != protocol or report["generation"]["model"] != manifest["model"]
                or report["instance"] != manifest["instance"]):
            raise ValueError("Unverified Guided report")
        verify_selection_replays(guided, attempts, enabled=False, expected_preference=True)


def verify_comparison(root, scan_roots):
    path = root / "comparison-manifest.json"
    manifest = _json(path)
    if manifest["study"].get("version") == 2:
        from .matrix import verify_matrix

        return verify_matrix(root, scan_roots, manifest)
    study = DesignComparison.model_validate(manifest["study"])
    order = study.execution_order(manifest["order"])
    plan_dir = root / "plan"
    roots = [plan_dir, *(root / name for name in order)]
    if any(p.is_symlink() or any(f.is_symlink() for f in p.rglob("*")) for p in roots):
        raise ValueError("Unexpected link in comparison evidence")
    scan_roots.extend(roots)
    receipt = _json(root / "comparison.json")
    record = _json(plan_dir / "handoff.json")
    cid = record["conversation"]
    control = comparison.comparison_plan(study)
    profile = study.settings()["prompt_profile"]
    if (not manifest["instance"] or not manifest["model"]
            or receipt["manifest_sha256"] != sha(path.read_bytes())
            or receipt["implementation"] != comparison.implementation_pins()
            or receipt["handoff_sha256"] != sha((plan_dir / "handoff.json").read_bytes())
            or receipt["conversation"] != cid or receipt["investigation"] != record["status"]
            or receipt["shared_dispatches"] != record["dispatches"]
            or receipt["remaining"] != study.calls_per_stage - record["dispatches"]
            or _json(plan_dir / "prompt-manifest.json") != comparison.comparison_prompts(control, profile)):
        raise ValueError("Inconsistent shared investigation")
    usage, events, catalog = _stage(plan_dir, plan_dir, cid, manifest, study.calls_per_stage, [], receipt)
    if (_digest(events) != receipt["history_sha256"] or catalog["stable_tools"] is not True
            or not events[1]["llm_message"]["content"][0]["text"].endswith(
                draft_usage_guidance(_json(plan_dir / "base-usage.json")))):
        raise ValueError("Unverified investigation history")
    verify_handoff(plan_dir, usage, {cid: events}, enabled=True, flags=control.flags, investigation_only=True)
    if record["status"] not in {"ready", "fallback"} or tuple(receipt["branches"]) != order:
        raise ValueError("Incomplete design comparison")
    ids = {cid}
    for name in order:
        _verify_writer(root / name, study, receipt, events, catalog, manifest, ids)
    if {p.name for p in (plan_dir / "trajectory").iterdir() if p.is_dir()} != ids:
        raise ValueError("Unregistered conversation")
