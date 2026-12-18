"""Verify matrix paths, shared SDK prefixes, budget accounting and isolated repairs."""
from dataclasses import asdict

from ..artifacts import sha
from ..config.matrix import WriterMatrix
from ..generation.pipeline.accounting import charges, evidence_digests
from ..generation.pipeline.matrix import implementation_pins, resolve
from ..generation.repair.policy import RepairPolicy
from .draft_audit import _draft_context_errors, _draft_quality_errors
from .handoff import verify_handoff
from .previews import _preview_event_ids, _verify_previews
from .recoveries import verify_recoveries
from .selection import verify_selection_replays
from .traces import _json, _verify_trace


def _stage(stage, folder, cid, ids, row, provider, entry, inherited=0, previews=()):
    path = stage / "usage.json"
    usage = _json(path)
    runtime = provider["runtime"]
    if (type(inherited) is not int or type(usage["dispatch_count"]) is not int
            or len(usage["input_token_estimates"]) != usage["dispatch_count"]
            or usage["model"] != provider["model"] or cid in ids or usage["dispatch_limit"] != row.calls_per_stage
            or usage.get("inherited_dispatches", 0) != inherited
            or usage["input_token_limit_per_call"] != runtime["input_cap"]
            or usage["output_token_limit_per_call"] != runtime["output_cap"]
            or any(usage[k] != runtime[k] for k in ("writer_thinking", "reasoning_effort", "request_timeout_seconds"))
            or len(usage["chat_dispatches"]) + len(usage.get("responses_dispatches", [])) != usage["dispatch_count"]
            or entry["stages"][stage.name] != {**charges(usage, inherited), "evidence": evidence_digests(stage)}):
        raise ValueError("Inconsistent matrix usage")
    ids.add(cid)
    traces = _verify_trace(stage, usage, trace_root=folder)
    if set(traces) != {cid}:
        raise ValueError("Unexpected conversation")
    if "recover_submissions" in row.writer_interventions:
        verify_recoveries(usage, traces, single="single_submission" in row.writer_interventions)
    _verify_previews(stage, usage["sdk_turns"], traces, frozenset(previews))
    return usage, traces


def _prefix(case, owners, previous, usage, events):
    for stage, name in reversed(owners.items()):
        if stage == "context" or name == case.name:
            continue
        parent, parent_events, boundaries = previous[name]
        draft = case.parent / name / "draft"
        boundary = boundaries[stage]
        before, end = boundary["dispatches"], boundary["events"]
        turns = parent["sdk_turns"][:boundary["turns"]]
        if stage == "plan":
            expected = _json(draft / "handoff.json")["dispatches"]
        elif stage == "draft" and (draft / "draft-quality.json").exists():
            expected = _json(draft / "draft-quality.json")["draft_dispatches"]
        else:
            expected = parent["dispatch_count"]
        if (before != expected or not turns or turns[-1]["start_event_index"] + turns[-1]["event_count"] != end
                or events[:end] != parent_events[:end] or usage.get("inherited_dispatches") != before
                or any(usage.get(k, [])[:before] != parent.get(k, [])[:before]
                       for k in ("input_token_estimates", "chat_dispatches", "responses_dispatches", "calls"))):
            raise ValueError("Shared prefix mismatch")
        if stage != "plan":
            left = _json(draft / "screening.json")
            right = _json(case / "draft/screening.json")
            if left[0] != right[0] or stage == "repair" and left != right:
                raise ValueError("Shared screening mismatch")
        return
    if usage.get("inherited_dispatches", 0):
        raise ValueError("Independent run claimed inherited calls")


def _screening(stage):
    rows = _json(stage / "screening.json")
    for i, row in enumerate(rows, 1):
        path = stage / f"candidate-{i}.py"
        if row["artifact"] != path.name or sha(path.read_bytes()) != row["sha256"]:
            raise ValueError("Invalid matrix candidate")
    return rows


def _writer(case, row, owners, previous, entry, manifest, ids):
    stage = case / "draft"
    folder = case.parent / owners.get("plan", owners["draft"]) / "draft"
    provider = manifest["providers"][row.provider]
    plan, _, prompts = resolve(row)
    cid = entry["conversation"]
    usage, traces = _stage(stage, folder, cid, ids, row, provider, entry, entry["inherited"])
    events = traces[cid]
    from .comparison import _digest

    tools = _json(folder / "trajectory" / cid / "base_state.json")["agent"]["tools"]
    if entry["snapshot"] != {"history_sha256": _digest(events), "tools_sha256": _digest(tools)}:
        raise ValueError("Draft conversation changed")
    _prefix(case, owners, previous, usage, events)
    previous[row.label] = usage, events, entry.get("boundaries", {})
    verify_handoff(stage, usage, traces, enabled="phased_draft" in plan.flags, flags=plan.flags)
    if _json(stage / "prompt-manifest.json") != prompts:
        raise ValueError("Mismatched writer settings")
    attempts = _screening(stage)
    submissions = [e["action"] for e in events if e["kind"] == "ActionEvent" and e["tool_name"] == "submit_test"]
    if not any((sha(a["source"].encode()), a["behavior"]) == (attempts[0]["sha256"], attempts[0]["behavior"])
               for a in submissions):
        raise ValueError("No matching draft submission")
    if plan.access:
        original = case.parent / owners["context"] / "draft/base-usage.json"
        if ((stage / "base-usage.json").read_bytes() != original.read_bytes()
                or _draft_context_errors(case, row.arms, expect_access=plan.access,
                                         traced_setup="traced_setup" in plan.flags)):
            raise ValueError("Unverified context")
    if "draft_quality" in plan.flags:
        opts = asdict(RepairPolicy.from_flags(plan.flags))
        opts.pop("api_contracts")
        if _draft_quality_errors(case, row.arms, plan.limit, draft_traces=traces, **opts):
            raise ValueError("Unverified matrix repair")
    for arm in row.arms:
        revision = case / arm
        protocol = _json(revision / "protocol.json")
        focused = "focused_refinement" in plan.flags or arm == "guided_focused"
        rid = protocol["revision_conversation"]
        _, revised = _stage(revision, revision if focused else folder, rid, ids, row, provider, entry,
                            previews=() if focused else _preview_event_ids(traces))
        attempts = _screening(revision)
        if (attempts[0]["sha256"] != entry["anchor_sha256"]
                or protocol.get("feedback_policy") != row.feedback_policy or protocol["arm"] != arm or protocol["draft_conversation"] != cid
                or (protocol.get("revision_context") == "focused") != focused
                or (not focused and revised[rid][:len(events)] != events)
                or protocol.get("writer_interventions", []) != list(plan.flags)
                or protocol["prompts"] != prompts or protocol["draft_sha256"] != entry["anchor_sha256"]):
            raise ValueError("Mismatched matrix refinement")
        if (revision / "selected.py").exists() or (revision / "report.json").exists():
            report = _json(revision / "report.json")
            if (report["generation"]["protocol"] != protocol or report["instance"] != manifest["instance"]
                    or report["generation"]["model"] != provider["model"]):
                raise ValueError("Mismatched matrix report")
            verify_selection_replays(revision, attempts,
                                     enabled="qualified_fallback" in plan.flags, expected_preference=True)


def verify_matrix(root, scan_roots, manifest):
    study = WriterMatrix.model_validate(manifest["study"])
    paths = study.explain(manifest["order"])
    folder = root / "variants"
    scan_roots.append(folder)
    receipt = _json(root / "comparison.json")
    if (not manifest["instance"] or not folder.is_dir() or folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*"))
            or set(paths) != {p.name for p in folder.iterdir()} or manifest["owners"] != paths
            or tuple(receipt["branches"]) != tuple(paths) or receipt["implementation"] != implementation_pins()
            or receipt["manifest_sha256"] != sha((root / "comparison-manifest.json").read_bytes())):
        raise ValueError("Invalid matrix provenance")
    ids, previous = set(), {}
    physical = logical = 0
    rows = {r.label: r for r in study.variants}
    for name, owners in paths.items():
        entry = receipt["branches"][name]
        if entry["status"] != "generated" or set(entry["stages"]) != {"draft", *rows[name].arms}:
            raise ValueError("Incomplete matrix")
        _writer(folder / name, rows[name], owners, previous, entry, manifest, ids)
        for stage in entry["stages"].values():
            physical += stage["physical"]
            logical += stage["logical"]
    if ({p.name for p in folder.glob("*/**/trajectory/*") if p.is_dir()} != ids
            or physical != receipt["physical_dispatches"] or logical != receipt["logical_dispatches"]):
        raise ValueError("Unreconciled comparison")
