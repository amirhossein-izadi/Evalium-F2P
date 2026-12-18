"""Reconcile every repair opportunity against its parent, prompt and SDK action."""

from ..artifacts import sha
from ..generation.pipeline.diagnostics import error_citation
from ..generation.repair.draft_quality import body_reach
from ..generation.repair.failure_repair import repair_evidence
from ..generation.repair.repair_prompt import final_guidance, repair_prompt
from ..generation.repair.setup_import import proposal as import_proposal
from ..generation.repair.repair_progress import blocked_access, checkpoint, progress_note, trivial_submission


def verify_iterations(record, rows, anchor, usage, limit, traces, *, prerequisites, setup_probe=False,
                      progress=False, stage=None, teardown=False, retain_trigger=False,
                      scoped_oracle=False, observable_repair=False, joint_repair=False,
                      adaptive_joint_repair=False, branch_repair=False):
    fixed_joint = joint_repair and not adaptive_joint_repair
    steps = record["steps"]
    before = record["draft_dispatches"]
    extra = record["extra_dispatches"]
    mechanical = record["mechanical"]
    if (type(mechanical) is not bool or record["action"] != "iterative"
            or type(before) is not int or type(extra) is not int or not 1 <= before <= limit
            or not 0 <= extra <= limit - before or usage["dispatch_limit"] != limit
            or usage["dispatch_count"] != before + extra or len(steps) > limit - before
            or sum(step["calls"] for step in steps) != extra):
        raise ValueError("invalid iterative repair budget")
    turns = usage["sdk_turns"]
    if len(turns) <= len(steps) or len(traces) != 1:
        raise ValueError("missing draft or repair turn")
    cursor = int(mechanical)
    terminal = None
    repeated = None
    imported = record.get("setup_import")
    if "setup_import" in record and (not progress or not isinstance(imported, dict) or not imported):
        raise ValueError("unregistered setup import")
    used_import = False
    for i in range(len(steps) + 1):
        if imported and not used_import and rows[cursor]["sha256"] == imported.get("input"):
            parent = rows[cursor]
            proposed = import_proposal(stage, parent)
            if (terminal or parent["behavioral_candidate"] or not proposed or proposed[1] != imported
                    or cursor + 1 >= len(rows) or rows[cursor+1]["behavior"] != parent["behavior"]
                    or proposed[0].encode() != (stage / rows[cursor+1]["artifact"]).read_bytes()
                    or rows[cursor+1]["sha256"] != imported["output"]):
                raise ValueError("invalid mechanical setup import")
            cursor += 1
            used_import = True
        if i == len(steps):
            break
        step = steps[i]
        row = rows[cursor]
        evidence = repair_evidence(row, fixed_joint=fixed_joint)
        if (terminal or not evidence or step["input"] != row["sha256"] or step["evidence"] != evidence
                or step["after_import"] is not (mechanical and i == 0)
                or type(step["calls"]) is not int or step["calls"] not in (0, 1)):
            raise ValueError("invalid repair input")
        edit = imported if used_import and imported["output"] == row["sha256"] else None
        guidance = final_guidance(evidence, limit - before - sum(s["calls"] for s in steps[:i])) if progress else None
        if step.get("setup_import") != edit or step.get("final_guidance") != guidance:
            raise ValueError("incorrect setup or last dispatch evidence")
        if ("prerequisites" in step) != prerequisites:
            raise ValueError("unexpected prerequisite policy")
        if prerequisites:
            check = step["prerequisites"]
            if check["candidate"] != row["sha256"] or check["kind"] != evidence["kind"]:
                raise ValueError("mismatched prerequisite evidence")
            if check["status"] == "diagnostic_only" and set(check["observed"]) != {"base", "head"}:
                raise ValueError("incomplete prerequisite probe")
        turn = turns[len(turns) - len(steps) + i]
        events = traces[turn["conversation_id"]]
        start = turn["start_event_index"]
        restore = None
        if progress:
            anchor = checkpoint(anchor, row, stage=stage)
            expected = progress_note(rows[:cursor + 1], anchor, stage=stage, retain_trigger=retain_trigger,
                                     fixed_joint=fixed_joint)
            if evidence.get("exception") == "AttributeError":
                if blocked := blocked_access(row, (stage / row["artifact"]).read_bytes()):
                    expected["blocked_access"] = blocked
            if repeated and steps[i - 1].get("duplicate"):
                expected["retry_duplicate"] = repeated
            if step.get("progress") != expected:
                raise ValueError("inconsistent repair progress")
            if expected.get("restore"):
                restore = (stage / anchor["artifact"]).read_bytes()
        elif "progress" in step:
            raise ValueError("unexpected repair progress")
        if scoped_oracle and evidence["kind"] == "passes_both":
            from ..generation.design.oracle_scope import scope_sites

            sites = scope_sites(stage, row)
            if step.get("oracle_scope", {}) != sites or ("oracle_scope" in step) != bool(sites):
                raise ValueError("inconsistent oracle scope")
        elif "oracle_scope" in step:
            raise ValueError("unexpected oracle scope")
        if observable_repair and restore is None:
            from ..generation.repair.observable_repair import observable_hint

            hint = observable_hint(stage, row, evidence)
            if step.get("observable") != hint or ("observable" in step) != bool(hint):
                raise ValueError("inconsistent observable evidence")
        elif "observable" in step:
            raise ValueError("unexpected observable evidence")
        if setup_probe and restore is None:
            from ..generation.tools.setup_probe import verify_setup

            source = (stage / row["artifact"]).read_bytes()
            if sha(source) != row["sha256"]:
                raise ValueError("setup source digest mismatch")
            verify_setup(step.get("setup_probe"), source.decode(), evidence, row["observations"])
        elif "setup_probe" in step:
            raise ValueError("unregistered setup probe")
        target = anchor if restore is not None else row
        current = events[start:start + turn["event_count"]]
        unavailable = [error_citation(e) for e in current if e.get("kind") == "ConversationErrorEvent"
                       and e.get("code") == "LLMServiceUnavailableError"]
        invalid = None
        if joint_repair:
            from ..generation.repair.joint_repair import joint_hint, rejected_submit

            expected_joint = joint_hint(stage, rows[0], target, step.get("observable"),
                                        evidence=evidence if fixed_joint else None)
            if step.get("joint") != expected_joint or ("joint" in step) != bool(expected_joint):
                raise ValueError("inconsistent joint repair evidence")
            prior = steps[i - 1].get("invalid_submission") if i else None
            if step.get("retry_invalid") != prior or ("retry_invalid" in step) != bool(prior):
                raise ValueError("incorrect rejected submission reference")
            if not unavailable and not turn.get("model_timeout"):
                invalid = rejected_submit(current)
        elif {"joint", "retry_invalid", "invalid_submission"}.intersection(step):
            raise ValueError("unregistered joint repair")
        if adaptive_joint_repair:
            from ..generation.repair.adaptive_joint import repair_mode
            from ..generation.repair.branch_repair import branch_control

            control = branch_control(step, target, events[:start]) if branch_repair else None
            if step.get("branch_control") != control or ("branch_control" in step) != bool(control):
                raise ValueError("inconsistent branch control")
            fallback = "fixed" if branch_repair and not step.get("retry_invalid") else repair_mode(step)
            if not joint_repair or step.get("joint_mode") != ("opposite" if control else fallback):
                raise ValueError("inconsistent adaptive repair mode")
        elif {"joint_mode", "branch_control", "branch_result"}.intersection(step):
            raise ValueError("unregistered adaptive repair mode")
        reach = body_reach(target)
        expected_route = (restore is not None or evidence["kind"] == "passes_both") and reach["status"] == "miss"
        if ("route" in step) != expected_route or (expected_route and any(
                step["route"].get(k) != v for k, v in reach.items())):
            raise ValueError("invalid route evidence")
        prompt = repair_prompt(step, restore=restore)
        message = events[start - 1].get("llm_message", {}) if start else {}
        if (step["prompt_sha256"] != sha(prompt.encode()) or message.get("role") != "user"
                or [part.get("text") for part in message["content"]] != [prompt]):
            raise ValueError("mismatched repair prompt")
        if unavailable:
            if (len(unavailable) != 1 or not unavailable[0].get("event_id")
                    or unavailable[0] != turn.get("last_conversation_error") or turn.get("model_timeout")
                    or usage["usage_complete"] is not False or step["calls"] != 1 or step["output"] is not None
                    or any(e.get("kind") == "ActionEvent" for e in current)
                    or {"invalid_submission", "duplicate", "trivial"}.intersection(step)):
                raise ValueError("unverified provider interruption")
            terminal = "provider_unavailable"
            continue
        if invalid or "invalid_submission" in step:
            if (not invalid or step.get("invalid_submission") != invalid or step["calls"] != 1
                    or step["output"] is not None or {"trivial", "duplicate"}.intersection(step)):
                raise ValueError("unverified invalid submission")
            continue
        submissions = [e.get("action") for e in current
                       if e["kind"] == "ActionEvent" and e.get("tool_name") == "submit_test"]
        if any(not isinstance(action, dict) for action in submissions):
            raise ValueError("unverified rejected tool call")
        if progress:
            sources = [action["source"] for action in submissions]
            if "trivial" in step or (len(submissions) == 1 and trivial_submission(sources[0])):
                if (len(submissions) != 1 or not trivial_submission(sources[0])
                        or sha(sources[0].encode()) != step.get("trivial")
                        or "duplicate" in step or turn.get("model_timeout")
                        or step["calls"] != 1 or step["output"] is not None):
                    raise ValueError("unverified trivial submission")
                continue
        elif "trivial" in step:
            raise ValueError("unexpected trivial submission")
        if "duplicate" in step:
            digest = step["duplicate"]
            if (not progress or repeated or step["calls"] != 1 or step["output"] is not None
                    or i + 1 >= len(steps) or turn.get("model_timeout")
                    or digest not in {r["sha256"] for r in rows[:cursor + 1]}
                    or not any(sha(action["source"].encode()) == digest for action in submissions)):
                raise ValueError("unverified duplicate submission")
            repeated = digest
            continue
        if step["output"] is None:
            terminal = "no_new_submission"
            if record["stop"] == "model_timeout":
                if step["calls"] != 1 or usage["usage_complete"] or not turn.get("model_timeout"):
                    raise ValueError("inconsistent timeout accounting")
                terminal = "model_timeout"
            continue
        cursor += 1
        new = rows[cursor]
        if (step["calls"] != 1 or step["output"] != new["sha256"]
                or not any(sha(action["source"].encode()) == new["sha256"]
                           and action["behavior"] == new["behavior"] for action in submissions)):
            raise ValueError("unmatched repair submission")
    if imported and not used_import:
        raise ValueError("unaccounted setup import")
    if progress:
        anchor = checkpoint(anchor, rows[cursor], stage=stage)
    if "teardown" in record:
        from ..generation.repair.teardown import proposal

        if (not teardown or not progress or terminal or before + extra != limit or cursor + 2 != len(rows)
                or rows[cursor]["behavior"] != rows[-1]["behavior"]):
            raise ValueError("unexpected mechanical teardown")
        proposed = proposal(stage, anchor, rows[cursor])
        if (not proposed or proposed[1] != record["teardown"]
                or proposed[0] != (stage / rows[-1]["artifact"]).read_bytes()):
            raise ValueError("unverified mechanical teardown")
        cursor += 1
        terminal = "budget_exhausted"
        if rows[-1]["behavioral_candidate"]:
            terminal, anchor = "behavioral", rows[-1]
    if cursor + 1 != len(rows):
        raise ValueError("unaccounted repair candidate")
    if not terminal:
        if rows[-1]["behavioral_candidate"]:
            terminal, anchor = "behavioral", rows[-1]
        elif not repair_evidence(rows[-1], fixed_joint=fixed_joint):
            terminal = "ineligible"
        elif before + extra == limit:
            terminal = "budget_exhausted"
    if not terminal or terminal != record["stop"] or anchor["sha256"] != record["anchor_sha256"]:
        raise ValueError("incorrect repair outcome")
    if adaptive_joint_repair:
        from ..generation.repair.branch_repair import branch_result

        for step in steps:
            control = step.get("branch_control")
            if ("branch_result" in step) != bool(control) or (
                    control and step["branch_result"] != branch_result(control, anchor)):
                raise ValueError("inconsistent branch result")
    return anchor
