"""Audit draft evidence, shared repairs and fork recovery."""
import json
from hashlib import sha256

from .traces import _json, _verify_trace


def _draft_context_errors(case, arms, *, expect_access=False, traced_setup=False):
    from ..artifacts import sha

    path = case / "draft" / "base-usage.json"
    try:
        raw = path.read_bytes()
        evidence = json.loads(raw)
        if evidence.get("revision") != "base" or evidence.get("status") not in {"found", "no_public_api", "no_cited_call"}:
            return [f"{case.name}: invalid base-test context"]
        from .handoff import verify_traced_setup

        verify_traced_setup(evidence, traced_setup)
        access = evidence.get("access", {})
        kind = "dynamic_base_access" if expect_access == "dynamic" else "static_base_access"
        if expect_access and (access.get("kind") != kind
                              or access.get("mode") != (expect_access if isinstance(expect_access, str) else None)):
            return [f"{case.name}: missing or invalid base access context"]
        if expect_access == "dynamic" and not isinstance(access.get("trace", {}).get("routes"), list):
            return [f"{case.name}: missing dynamic access trace"]
        digest = sha(raw)
        return [f"{case.name}/{arm}: base-test context digest mismatch" for arm in arms
                if _json(case / arm / "protocol.json").get("draft_base_usage_sha256") != digest]
    except (OSError, ValueError, AttributeError):
        return [f"{case.name}: missing or unreadable base-test context evidence"]


def _shared_repair_errors(case, arms, dispatch_limit):
    """Bind the common anchor to the screened bytes in each registered fork."""
    from ..artifacts import sha

    stage = case / "draft"
    raw = (stage / "shared-repair.json").read_bytes()
    record = json.loads(raw)
    usage = _json(stage / "usage.json")
    before = record["draft_dispatches"]
    extra = record["repair_dispatches"]
    if (record["dispatch_limit"] != dispatch_limit or not 0 <= before < dispatch_limit
            or extra not in (0, 1) or before + extra != usage["dispatch_count"]):
        return [f"{case.name}: inconsistent shared dispatch accounting"]
    screened = _json(stage / "screening.json") if (stage / "screening.json").exists() else []
    attempts = [record["initial_sha256"], record["repair_sha256"]]
    if (record["repair_sha256"] and (not record["initial_sha256"] or not extra)
            or [h for h in attempts if h] != [r["sha256"] for r in screened]):
        return [f"{case.name}: shared screening history mismatch"]
    for row in screened:
        if sha((stage / row["artifact"]).read_bytes()) != row["sha256"]:
            return [f"{case.name}: shared candidate digest mismatch"]
    anchor = screened[-1]["sha256"] if screened else None
    if record["anchor_sha256"] != anchor or bool(arms) != bool(anchor):
        return [f"{case.name}: missing or inconsistent shared anchor"]
    for arm in arms:
        protocol = _json(case / arm / "protocol.json")
        fork = _json(case / arm / "screening.json")[0]
        if (protocol.get("shared_repair_sha256") != sha(raw) or protocol.get("draft_sha256") != anchor
                or fork["sha256"] != anchor or sha((case / arm / fork["artifact"]).read_bytes()) != anchor):
            return [f"{case.name}/{arm}: shared anchor digest mismatch"]
    return []


def _matches_failure_repair(stage, usage, evidence, mechanical, revision):
    """Bind the diagnosed retry to the actual final SDK turn and submission."""
    from ..generation.prompts.rendering import failure_repair_guidance

    turns = usage["sdk_turns"]
    if len(turns) < 2:
        return False
    last = turns[-1]
    events = _verify_trace(stage, usage)[last["conversation_id"]]
    start = last["start_event_index"]
    if start < 1 or turns[-2]["conversation_id"] != last["conversation_id"]:
        return False
    prompt = events[start - 1].get("llm_message", {})
    expected = failure_repair_guidance(evidence, mechanical=mechanical)
    if (prompt.get("role") != "user" or
            [part.get("text") for part in prompt["content"]] != [expected]):
        return False
    if revision is None:
        return True
    return any(
        event["kind"] == "ActionEvent" and event.get("tool_name") == "submit_test"
        and sha256(event["action"]["source"].encode()).hexdigest() == revision["sha256"]
        and event["action"]["behavior"] == revision["behavior"]
        for event in events[start:start + last["event_count"]]
    )


def _draft_quality_errors(case, arms, limit, *, draft_traces=None, failure_repair=False, iterative=False, prerequisites=False, setup_probe=False,
                          progress=False, teardown=False, retain_trigger=False,
                          scoped_oracle=False, observable_repair=False, joint_repair=False,
                          adaptive_joint_repair=False, branch_repair=False):
    """Reconcile both mechanical and model-produced repairs with each fork."""
    from ..scoring.evaluation import screening_verdict
    from ..generation.repair.draft_quality import body_reach, missing_unittest

    stage = case / "draft"
    raw = (stage / "draft-quality.json").read_bytes()
    record = json.loads(raw)
    usage = _json(stage / "usage.json")
    rows = _json(stage / "screening.json")
    action = record["action"]
    before, extra = record["draft_dispatches"], record["extra_dispatches"]
    mechanical = record["mechanical"] if iterative else action in {"import_unittest", "retry_after_import"}
    retry = action in {"retry_route", "retry_failure", "retry_after_import"}
    screened = 1 + int(mechanical)
    if not iterative and (not retry and action not in {"keep", "budget_exhausted", "import_unittest"}
            or not 1 <= before <= limit or extra not in (0, 1)
            or (extra and not retry) or (retry and before >= limit) or before + extra != usage["dispatch_count"]
            or before + extra > limit or limit != usage["dispatch_limit"]
            or (action == "budget_exhausted" and before != limit)):
        return [f"{case.name}: invalid draft recovery accounting"]
    restored = int(iterative and teardown and "teardown" in record)
    if (not screened <= len(rows) <= screened + extra + restored + int(iterative and progress and "setup_import" in record) or record["attempts"] != [row["sha256"] for row in rows]
            or any(row["artifact"] != f"candidate-{i}.py" or
                   sha256((stage / row["artifact"]).read_bytes()).hexdigest() != row["sha256"]
                   for i, row in enumerate(rows, 1))):
        return [f"{case.name}: invalid draft recovery history"]
    anchor = rows[0]
    reach = body_reach(anchor)
    if not iterative and any(record["route"].get(key) != value for key, value in reach.items()):
        return [f"{case.name}: inconsistent draft coverage evidence"]
    if mechanical:
        fixed = missing_unittest((stage / "candidate-1.py").read_bytes().decode(), anchor["observations"])
        if (not fixed or fixed.encode() != (stage / "candidate-2.py").read_bytes()
                or rows[1]["behavior"] != anchor["behavior"]):
            return [f"{case.name}: unexpected change during mechanical repair"]
        if screening_verdict(rows[1]) not in {"invalid_candidate", "infrastructure_failure", "inconsistent_replays"}:
            anchor = rows[1]
    if iterative:
        from .repair_loop import verify_iterations

        try:
            if len(set(record["attempts"])) != len(rows):
                raise ValueError("duplicate draft")
            anchor = verify_iterations(record, rows, anchor, usage, limit, draft_traces or _verify_trace(stage, usage),
                                       prerequisites=prerequisites, setup_probe=setup_probe, progress=progress, stage=stage, teardown=teardown,
                                       retain_trigger=retain_trigger, scoped_oracle=scoped_oracle,
                                       observable_repair=observable_repair, joint_repair=joint_repair,
                                       adaptive_joint_repair=adaptive_joint_repair, branch_repair=branch_repair)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return [f"{case.name}: inconsistent iterative repair ({type(exc).__name__})"]
        return _recovered_fork_errors(case, arms, raw, anchor)
    from ..generation.repair.failure_repair import repair_evidence

    route = not mechanical and reach["status"] == "miss" and screening_verdict(rows[0]) == "passes_on_both"
    evidence = repair_evidence(rows[screened - 1]) if failure_repair and not route else None
    if record.get("failure_repair") != evidence:
        return [f"{case.name}: inconsistent failure repair evidence"]
    expected = "import_unittest" if mechanical else "keep"
    if route:
        expected = "retry_route" if before < limit else "budget_exhausted"
    elif evidence and before < limit:
        expected = "retry_after_import" if mechanical else "retry_failure"
    elif evidence and not mechanical:
        expected = "budget_exhausted"
    if action != expected:
        return [f"{case.name}: unsupported draft recovery action"]
    if len(rows) > screened:
        if rows[-1]["sha256"] in {row["sha256"] for row in rows[:-1]}:
            return [f"{case.name}: unexpected draft resubmission"]
        if rows[-1]["behavioral_candidate"]:
            anchor = rows[-1]
    if retry and evidence and not _matches_failure_repair(
            stage, usage, evidence, mechanical, rows[-1] if len(rows) > screened else None):
        return [f"{case.name}: failure repair does not match SDK turn"]
    if anchor["sha256"] != record["anchor_sha256"]:
        return [f"{case.name}: wrong recovered draft"]
    return _recovered_fork_errors(case, arms, raw, anchor)


def _recovered_fork_errors(case, arms, raw, anchor):
    for arm in arms:
        protocol = _json(case / arm / "protocol.json")
        fork = _json(case / arm / "screening.json")[0]
        if (protocol.get("draft_quality_sha256") != sha256(raw).hexdigest()
                or protocol["draft_sha256"] != anchor["sha256"] or fork != {**anchor, "artifact": "candidate-1.py"}
                or sha256((case / arm / "candidate-1.py").read_bytes()).hexdigest() != anchor["sha256"]):
            return [f"{case.name}/{arm}: inconsistent recovered draft"]
    return []
