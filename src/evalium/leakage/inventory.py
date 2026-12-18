"""Verify case, stage, and trajectory provenance for leakage audits."""

import json
import re
from hashlib import sha256

from .adaptive import verify_adaptive
from .recoveries import verify_recoveries
from .selection import verify_frozen_selections, verify_selection_replays


def _json(path):
    return json.loads(path.read_text())


def _verify_trace(stage, usage):
    turns = usage["sdk_turns"]
    if not turns:
        raise ValueError("missing SDK turn ledger")
    expected = {}
    for turn in turns:
        cid = turn["conversation_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", cid):
            raise ValueError("invalid conversation id")
        end = turn["start_event_index"] + turn["event_count"]
        expected[cid] = max(end, expected.get(cid, 0))
    protocol = _json(stage / "protocol.json") if stage.name != "draft" else {}
    focused = protocol.get("revision_context") == "focused"
    if focused and set(expected) != {protocol["revision_conversation"]}:
        raise ValueError("unexpected focused SDK conversation")
    trace_root = stage if focused else stage.parent / "draft"
    traces = {}
    for cid, end in expected.items():
        if not end:
            raise ValueError("incomplete SDK trajectory")
        trace = trace_root / "trajectory" / cid
        state = _json(trace / "base_state.json")
        paths = sorted((trace / "events").glob("event-*.json"))
        if len(paths) != end or state["id"].replace("-", "") != cid:
            raise ValueError("incomplete SDK trajectory")
        events = [_json(path) for path in paths]
        if state["leaf_event_id"] != events[-1]["id"]:
            raise ValueError("incomplete SDK trajectory")
        for index, (path, event) in enumerate(zip(paths, events, strict=True)):
            if path.name != f"event-{index:05}-{event['id']}.json":
                raise ValueError("missing or mismatched SDK event")
        traces[cid] = events
    return traces


def _preview_event_ids(traces):
    return {event["id"] for events in traces.values() for event in events
            if event.get("tool_name") == "check_test" and event.get("kind") in {"ActionEvent", "ObservationEvent"}}


def _preview_events(turns, traces, inherited):
    expected_ids = _preview_event_ids(traces) - inherited
    pending = {}
    seen = set()
    for turn in turns:
        start, count = turn["start_event_index"], turn["event_count"]
        events = traces[turn["conversation_id"]]
        if start < 0 or count < 0 or start + count > len(events):
            raise ValueError("invalid SDK turn range")
        actions = 0
        for event in events[start:start + count]:
            if event.get("tool_name") != "check_test" or event.get("kind") not in {"ActionEvent", "ObservationEvent"}:
                continue
            event_id = event["id"]
            if event_id not in expected_ids or event_id in seen:
                raise ValueError("inherited or duplicate preview event in SDK turn")
            seen.add(event_id)
            if event["kind"] == "ActionEvent":
                source = event["action"]["source"]
                pending[event_id] = (event["tool_call_id"], sha256(source.encode()).hexdigest())
                actions += 1
            else:
                expected = pending.pop(event["action_id"], None)
                if expected is None or event["tool_call_id"] != expected[0] or event["observation"]["is_error"]:
                    raise ValueError("unbound preview observation")
                yield expected[1], json.loads(event["observation"]["payload"])
        if actions != turn.get("tool_actions", {}).get("check_test", 0):
            raise ValueError("preview action count disagrees with trajectory")
    if pending:
        raise ValueError("preview actions missing observations")
    if seen != expected_ids:
        raise ValueError("SDK turns omit preview events")


def _verify_previews(stage, turns, traces=None, inherited=frozenset(), *, instance=None):
    from ..evaluation import preview_verdict
    from ..sandbox import reference_verdict

    if traces is None:
        traces = _verify_trace(stage, {"sdk_turns": turns})
    previews = list(_preview_events(turns, traces, inherited))
    path = stage / "previews.json"
    if not previews and not path.exists():
        return
    ledger = _json(path)
    if not isinstance(ledger, list) or not ledger:
        raise ValueError("incomplete preview ledger")
    cache = {}
    index = 0
    for digest, feedback in previews:
        if feedback["sha256"] != digest or feedback["preview"] is not True:
            raise ValueError("preview feedback does not identify its action")
        if digest in cache:
            if feedback != cache[digest]:
                raise ValueError("cached preview feedback changed")
            continue
        if index >= len(ledger):
            raise ValueError("missing execution record for preview")
        row = ledger[index]
        observations = row["observations"]
        if (row["sha256"] != digest or row["feedback"] != feedback
                or [ob["revision"] for ob in observations] != ["base", "head"]
                or feedback["base"] != [observations[0]["status"]]
                or feedback["head"] != [observations[1]["status"]]):
            raise ValueError("inconsistent preview entry")
        index += 1
        score = reference_verdict(observations, instance)
        verdict = preview_verdict(score)
        if feedback["screening_verdict"] != verdict or feedback["base_failure_kind"] != score["failure_kind"]:
            raise ValueError("preview verdict disagrees with observations")
        if verdict != "infrastructure_failure":
            cache[digest] = feedback
    if index != len(ledger):
        raise ValueError("unmatched preview execution records")


def _writer_prompts(manifest):
    """Compare the writer surface without injecting post-freeze judge assets into it."""
    prompts = manifest.get("prompts")
    if not manifest.get("semantic_judges"):
        return prompts
    writer = dict(prompts)
    if not writer.pop("review_protocol_sha256", None):
        raise ValueError("missing semantic review fingerprints")
    assets = dict(writer["asset_sha256"])
    for name in ("semantic_judge.md", "scenario_checklist.md"):
        if not assets.pop(name, None):
            raise ValueError("missing semantic review asset")
    return {**writer, "asset_sha256": assets}


def _verify_paired_focus(case):
    full, focused = (case / name for name in ("guided", "guided_focused"))
    a, b = (_json(path / "protocol.json") for path in (full, focused))
    history = _json(case / "draft" / "screening.json")
    if "draft_quality" in a.get("writer_interventions", []):
        digest = _json(case / "draft" / "draft-quality.json")["anchor_sha256"]
        anchor = next(({**row, "artifact": "candidate-1.py"} for row in history if row["sha256"] == digest), None)
        if anchor is None:
            raise ValueError("Missing selected draft")
    else:
        anchor = history[-1]
    if (not a.get("revision_prompt") or not b["revision_prompt"].endswith("\n" + a["revision_prompt"])
            or a.get("revision_context") is not None or b.get("revision_context") != "focused"
            or a["revision_conversation"] == b["revision_conversation"]
            or any(a[key] != b[key] for key in ("draft_conversation", "draft_sha256", "common_coverage_targets",
                                               "uncovered_changed_lines_shown", "uncovered_changed_branches_shown"))
            or a["draft_sha256"] != anchor["sha256"]
            or _json(full / "usage.json")["dispatch_limit"] != _json(focused / "usage.json")["dispatch_limit"]):
        raise ValueError("Mismatched paired refinement evidence")
    for path in (full, focused):
        trial = _json(path / "screening.json")[0]
        if trial != anchor or sha256((path / trial["artifact"]).read_bytes()).hexdigest() != anchor["sha256"]:
            raise ValueError("Mismatched paired refinement anchor")


def _inventory(root):
    manifest = _json(root / "experiment.json")
    problems = []
    models, instances = manifest["models"], manifest["instances"]
    if not models or not instances:
        raise ValueError("empty experiment assignment")
    if manifest.get("compare_originals"):
        comparison = _json(root / "developer" / "comparison.json")
        if ({row["instance"] for row in comparison} != set(instances)
                or any(not isinstance(row.get("developer_tests"), list) for row in comparison)):
            problems.append("missing developer comparison")
    for instance in manifest["panel_hashes"]:
        panel = _json(root / "panels" / instance / "discrimination.json")
        if (panel["instance"] != instance or not panel["variants"]
                or panel["panel_sha256"] != manifest["panel_hashes"][instance]):
            problems.append(f"{instance}: missing panel markers")
    refinement = manifest.get("refinement_protocol", "legacy")
    prefer_revision = manifest["contrast"] != "off" or bool(manifest.get("judge")) or refinement != "legacy"
    for model in models:
        folder = root / "models" / model["label"]
        cohort = _json(folder / "cohort.json")
        from ..benchmark import generation_arms
        arms = generation_arms(contrast=manifest["contrast"] != "off", judge=manifest.get("judge", False),
                               refinement_protocol=refinement, writer_interventions=manifest.get("writer_interventions", ()))
        if (cohort["model"] != model["model"] or cohort["instances"] != instances
                or cohort["arms"] != arms
                or cohort.get("evidence_schema") != manifest.get("evidence_schema")
                or cohort.get("build_inputs_sha256") != manifest.get("build_inputs_sha256")
                or cohort.get("prompts") != _writer_prompts(manifest)
                or cohort.get("draft_access_context") != manifest.get("draft_access_context")
                or cohort.get("feedback_policy") != manifest.get("feedback_policy")
                or cohort.get("writer_interventions", []) != manifest.get("writer_interventions", [])):
            problems.append(f"{folder.name}: inconsistent cohort")
        for instance in instances:
            case = folder / instance
            result = _json(case / "result.json")
            statuses = {r["arm"]: r["status"] for r in result["runs"]}
            if (result["instance"] == instance and result.get("finished") is True
                    and result.get("status") == "error" and not statuses):
                problems.append(f"{instance}: stopped in {result.get('phase', 'unknown phase')} "
                                f"before recording arms ({result.get('error_type', 'unknown error')})")
                continue
            if result["instance"] != instance or not cohort["arms"] or len(statuses) != len(result["runs"]) or set(statuses) != set(cohort["arms"]):
                problems.append(f"{instance}: incomplete arm ledger")
            stages = ["draft", *(arm for arm in cohort["arms"] if statuses.get(arm) != "no_shared_draft")]
            if (manifest.get("draft_access_context") or (
                    manifest.get("protocol_revision", 0) >= 8
                    and manifest.get("refinement_protocol") == "historical" and manifest.get("base_examples", True))):
                problems.extend(_draft_context_errors(case, stages[1:],
                                                      expect_access=manifest.get("draft_access_context", False),
                                                      traced_setup="traced_setup" in manifest.get("writer_interventions", [])))
            interventions = manifest.get("writer_interventions", [])
            for arm in stages[1:]:
                protocol = _json(case / arm / "protocol.json")
                if (protocol.get("writer_interventions", []) != interventions
                        or (protocol.get("revision_context") == "focused") != (
                            ("focused_refinement" in interventions or arm == "guided_focused")
                            and protocol.get("adaptive_decision") not in {"all_detected", "no_rivals", "no_confirmed_gap"})):
                    problems.append(f"{case.name}/{arm}: inconsistent writer interventions")
                if manifest.get("feedback_policy") and protocol.get("feedback_policy") != manifest["feedback_policy"]:
                    problems.append(f"{case.name}/{arm}: inconsistent feedback policy")
            if "paired_focus" in interventions and len(stages) > 1:
                _verify_paired_focus(case)
            if "draft_quality" in interventions and len(stages) > 1:
                problems.extend(_draft_quality_errors(
                    case, stages[1:], cohort["review_protocol"]["draft_call_limit"],
                    failure_repair="failure_repair" in interventions,
                    iterative="iterative_repair" in interventions,
                    retain_trigger="retain_trigger" in interventions,
                    scoped_oracle="scoped_oracle" in interventions,
                    joint_repair="joint_repair" in interventions,
                    adaptive_joint_repair="adaptive_joint_repair" in interventions,
                    branch_repair="branch_repair" in interventions,
                    observable_repair="observable_repair" in interventions,
                    progress="progress_repair" in interventions,
                    teardown="restore_teardown" in interventions,
                    prerequisites="prerequisite_checks" in interventions,
                    setup_probe="setup_probe" in interventions,
                ))
            if manifest.get("refinement_protocol") == "repair_probe":
                problems.extend(_shared_repair_errors(case, stages[1:], cohort["review_protocol"]["draft_call_limit"]))
            if manifest.get("refinement_protocol") == "hardening":
                if "judge" in stages:
                    problems.extend(_hardening_errors(case / "judge"))
                if "hardening_control" in stages:
                    problems.extend(_hardening_errors(case / "hardening_control"))
            problems.extend(_stage_errors(
                root, case, stages, all(v == "no_shared_draft" for v in statuses.values()),
                refinement_protocol=refinement, expected_preference=prefer_revision,
                writer_flags=interventions,
            ))
    frozen = root / "frozen"
    if frozen.exists():
        from ..study import read_frozen

        try:
            verify_frozen_selections(root, read_frozen(frozen))
        except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            problems.append(f"frozen selection: {exc}")
    return problems


def _hardening_errors(stage):
    from ..case import sha
    from ..generation.hardening import promotion, verify_measurement
    from ..generation.assertion_repair import verify_repair

    try:
        ledger = _json(stage / "hardening.json")
        screened = _json(stage / "screening.json")
        report = _json(stage / "report.json")
        rows = ledger["attempts"]
        if not rows or len(rows) != len(screened) or report["hardening"] != ledger:
            raise ValueError("incomplete hardening history")
        offered = {edit["id"] for edit in ledger["offered_edits"]}
        expected = offered if any(row["reference_eligible"] for row in rows) else set()
        protocol = report["generation"].get("protocol", {})
        v2 = "hardening_v2" in protocol.get("writer_interventions", [])
        if "adaptive_hardening" in protocol.get("writer_interventions", []):
            verify_adaptive(stage, protocol, _json(stage / "usage.json"), ledger)
        if v2 and sha((stage / "behavior-review.json").read_bytes()) != protocol["review_sha256"]:
            raise ValueError("Review identity mismatch")
        version = "public-rivals-no-loss-v2" if v2 else "public-rivals-no-loss-v1"
        if (ledger["protocol"] != version or len(offered) != len(ledger["offered_edits"])
                or set(ledger["controls"]) != expected
                or any(control["revision"] != "head" for control in ledger["controls"].values())):
            raise ValueError("inconsistent hardening control inventory")
        incumbent = rows[0]
        repairs = 0
        isolated = "isolated_assertions" in report["generation"].get("protocol", {}).get("writer_interventions", [])
        if isolated != ("automatic_repairs" in ledger):
            raise ValueError("Mismatched repair policy")
        for index, (row, screen) in enumerate(zip(rows, screened, strict=True)):
            path = stage / row["artifact"]
            if path.parent != stage or path.is_symlink() or sha(path.read_bytes()) != row["sha256"]:
                raise ValueError("hardening candidate mismatch")
            if "assertion_repair" in screen:
                repairs += 1
                verify_repair(stage, incumbent, screened[index-1] if index else None, screen, repairs)
            elif row["artifact"].startswith("repair-"):
                raise ValueError("Missing repair evidence")
            verify_measurement(row, screen, ledger["controls"])
            if index:
                decision = promotion(incumbent, row)
                if protocol.get("adaptive_decision") == "guided_fallback":
                    from ..generation.hardening import guided_promotion

                    decision = guided_promotion(incumbent, row, screened)
                elif v2:
                    from ..generation.saturated import saturated_decision

                    decision = saturated_decision(decision, stage, incumbent, row, screened,
                                                  ledger["controls"], protocol["review_sha256"])
                if ("gap_assertions" in protocol.get("writer_interventions", [])
                        and protocol.get("adaptive_decision") != "guided_fallback"):
                    from ..generation.gap_assertions import verify_gain
                    decision = verify_gain(
                        decision, stage, incumbent, row, allow_fixtures="qualification" in ledger
                    )
                if row["promotion"] != decision:
                    raise ValueError("hardening promotion mismatch")
                if decision["promoted"]:
                    incumbent = row
        if repairs != ledger.get("automatic_repairs", 0):
            raise ValueError("Invalid repair count")
        if (ledger["selected"] != incumbent["artifact"] or ledger["selected_sha256"] != incumbent["sha256"]
                or report["candidate_sha256"] != incumbent["sha256"]
                or report["generation"]["selected"] != incumbent["artifact"]
                or sha((stage / "selected.py").read_bytes()) != incumbent["sha256"]):
            raise ValueError("hardening selection mismatch")
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        return [f"{stage.parent.name}/{stage.name}: invalid hardening evidence ({type(exc).__name__})"]
    return []


def _draft_context_errors(case, arms, *, expect_access=False, traced_setup=False):
    from ..case import sha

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
    from ..case import sha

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


def _verify_public_history(stage, entries):
    from ..generation.public_surface import public_surface

    known = set()
    for row in entries:
        path = stage / row["artifact"]
        if path.parent != stage or path.is_symlink() or not re.fullmatch(r"(candidate|repair)-[0-9]+\.py", path.name):
            raise ValueError("unexpected candidate path in public-only screening history")
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("public-only candidate digest mismatch")
        if public_surface(data.decode())["status"] == "private_access":
            raise ValueError("private API use in public-only screening history")
        known.add(row["sha256"])
    if stage.name != "draft":
        selected = stage / "selected.py"
        if selected.is_symlink() or sha256(selected.read_bytes()).hexdigest() not in known:
            raise ValueError("selected candidate absent from public-only screening history")


def _stage_errors(root, case, stages, no_draft, *, instance=None, refinement_protocol=None,
                  expected_preference=None, writer_flags=()):
    problems = []
    draft_previews = frozenset()
    for name in stages:
        stage = case / name
        try:
            usage = _json(stage / "usage.json")
            protocol = _json(stage / "protocol.json") if name != "draft" else {}
            if name in {"judge", "hardening_control"} and "adaptive_hardening" in writer_flags:
                if (refinement_protocol != "hardening" or "adaptive_hardening" not in protocol["writer_interventions"]
                        or ("contract_hardening" in writer_flags) != ("contract_hardening" in protocol["writer_interventions"])
                        or _json(stage / "report.json")["generation"]["protocol"] != protocol):
                    raise ValueError("Unexpected adaptive protocol")
                verify_adaptive(stage, protocol, usage, _json(stage / "hardening.json"))
                if not usage["dispatch_count"]:
                    if "public_surface" in writer_flags:
                        _verify_public_history(stage, _json(stage / "screening.json"))
                    continue
            if "skip_reason" in protocol:
                from .saturation import verify_skipped_stage

                if expected_preference is not False or refinement_protocol != "legacy":
                    raise ValueError("Unexpected skipped refinement")
                verify_skipped_stage(stage, protocol, usage)
                continue
            traces = _verify_trace(stage, usage)
            if name == "draft":
                from .handoff import verify_handoff

                verify_handoff(stage, usage, traces, enabled="phased_draft" in writer_flags, flags=writer_flags)
            if "recover_submissions" in writer_flags:
                verify_recoveries(usage, traces, single="single_submission" in writer_flags)
            elif "submission_recoveries" in usage:
                raise ValueError("unexpected submission recovery ledger")
            inherited = frozenset()
            if name == "draft":
                draft_previews = _preview_event_ids(traces)
            elif protocol.get("revision_context") != "focused":
                inherited = draft_previews
            _verify_previews(stage, usage["sdk_turns"], traces, inherited, instance=instance)
            if name != "draft":
                if (protocol["arm"] != name or
                        usage["sdk_turns"][-1]["conversation_id"] != protocol["revision_conversation"]):
                    raise ValueError("arm and conversation disagree")
                (stage / "selected.py").stat()
                if name in {"judge", "review"}:
                    _json(stage / "behavior-review.json")
            if name != "draft" or not no_draft:
                entries = _json(stage / "screening.json")
                if not entries:
                    raise ValueError("missing screening observations")
                if "public_surface" in writer_flags:
                    _verify_public_history(stage, entries)
                else:
                    for row in entries:
                        (stage / row["artifact"]).stat()
                if name != "draft":
                    if "paired_refinement" in writer_flags:
                        from .refinement_trial import verify_continuation

                        if _json(stage / "report.json")["generation"]["protocol"] != protocol:
                            raise ValueError("Inconsistent paired refinement protocol")
                        verify_continuation(name, protocol, usage, entries, traces)
                    behavioral = "behavioral_selection" in protocol.get("writer_interventions", [])
                    hardening = name in {"judge", "hardening_control"} and refinement_protocol == "hardening"
                    enabled = behavioral or "qualified_fallback" in protocol.get("writer_interventions", []) and not hardening
                    try:
                        verify_selection_replays(stage, entries, enabled=enabled, behavioral=behavioral, hardening=hardening,
                                                 expected_preference=expected_preference, instance=instance)
                        # Selection verification checks artifact paths and hashes before reconstruction.
                        if "preserve_on_gain" in writer_flags:
                            from .scenario import verify_preservation

                            verify_preservation(stage, entries)
                        if "scenario_extension" in writer_flags:
                            from .scenario import verify_extension

                            verify_extension(stage, protocol, entries, usage["sdk_turns"], traces)
                    except ValueError as exc:
                        problems.append(f"{stage.relative_to(root)}: {exc}")
        except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            problems.append(f"{stage.relative_to(root)}: {type(exc).__name__}")
    return problems


def _study_inventory(root, scan_roots, panels):
    from ..case import Instance, available_cases, sha

    design = _json(root / "design.json")
    results = _json(root / "results.json")
    if results["design_sha256"] != sha((root / "design.json").read_bytes()) or not design["cases"]:
        raise ValueError("missing or mismatched study design")
    problems = []
    configured_cases = set(available_cases())
    for spec in design["cases"]:
        case = root / spec["instance"]
        outcome = results["cases"][spec["instance"]]
        stages = ["draft", *design["arms"]]
        scan_roots.extend(case / stage for stage in stages)
        instance = Instance.load(case.name) if case.name in configured_cases else None
        problems.extend(_stage_errors(root, case, stages, no_draft=False, instance=instance,
                                      refinement_protocol=design.get("refinement_protocol"),
                                      writer_flags=design.get("writer_interventions", [])))
        panel_path = case / "panel-results.json"
        panels.append(panel_path)
        panel = _json(panel_path)
        if (panel["instance"] != spec["instance"] or panel["panel_sha256"] != spec["panel_sha256"]
                or not panel["variants"] or outcome["status"] != "complete"):
            problems.append(f"{case.name}: incomplete panel inventory")
    return problems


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


def _draft_quality_errors(case, arms, limit, *, failure_repair=False, iterative=False, prerequisites=False, setup_probe=False,
                          progress=False, teardown=False, retain_trigger=False,
                          scoped_oracle=False, observable_repair=False, joint_repair=False,
                          adaptive_joint_repair=False, branch_repair=False):
    """Reconcile both mechanical and model-produced repairs with each fork."""
    from ..evaluation import screening_verdict
    from ..generation.draft_quality import body_reach, missing_unittest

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
            anchor = verify_iterations(record, rows, anchor, usage, limit, _verify_trace(stage, usage),
                                       prerequisites=prerequisites, setup_probe=setup_probe, progress=progress, stage=stage, teardown=teardown,
                                       retain_trigger=retain_trigger, scoped_oracle=scoped_oracle,
                                       observable_repair=observable_repair, joint_repair=joint_repair,
                                       adaptive_joint_repair=adaptive_joint_repair, branch_repair=branch_repair)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return [f"{case.name}: inconsistent iterative repair ({type(exc).__name__})"]
        return _recovered_fork_errors(case, arms, raw, anchor)
    from ..generation.failure_repair import repair_evidence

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
