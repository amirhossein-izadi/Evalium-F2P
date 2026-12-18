"""Use the remaining shared budget to resolve successive execution blockers."""
from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.llm.exceptions import LLMServiceUnavailableError, LLMTimeoutError

from ...artifacts import sha, write_json
from .draft_quality import _retry_once, route_evidence
from .failure_repair import repair_evidence
from .repair_prompt import final_guidance, repair_prompt
from .repair_progress import blocked_access, checkpoint, progress_note
from ..tools.prerequisites import check_prerequisites
from .setup_import import try_import


def _step(reviewer, row, evidence, *, after_import, prerequisites, api_contracts, resume=None):
    step = {"input": row["sha256"], "evidence": evidence, "after_import": after_import}
    if resume or evidence["kind"] == "passes_both":
        route = route_evidence(reviewer.sandbox, resume or row)
        if route["status"] == "miss":
            if api_contracts:
                from ..context.api_contracts import api_contracts as collect

                case = reviewer.sandbox.case
                if contracts := collect(case.base, case.instance.issue, route["targets"]):
                    route["base_api_contracts"] = contracts
            step["route"] = route
    if prerequisites:
        source = (reviewer.output / row["artifact"]).read_bytes()
        step["prerequisites"] = check_prerequisites(reviewer.sandbox, source.decode(), evidence)
    return step


def repair_loop(conversation, reviewer, anchor, *, mechanical, prerequisites, api_contracts,
                progress=False, teardown=False, retain_trigger=False, setup_probe=False,
                scoped_oracle=False, observable_repair=False, joint_repair=False,
                adaptive_joint_repair=False, branch_repair=False):
    """Compatibility entry point for experiments starting with a screened test."""
    from .policy import RepairPolicy

    policy = RepairPolicy(
        prerequisites=prerequisites, api_contracts=api_contracts, progress=progress, teardown=teardown,
        retain_trigger=retain_trigger, setup_probe=setup_probe, scoped_oracle=scoped_oracle,
        observable_repair=observable_repair, joint_repair=joint_repair,
        adaptive_joint_repair=adaptive_joint_repair, branch_repair=branch_repair,
    )
    return run_repairs(conversation, reviewer, anchor, policy, mechanical=mechanical)


def run_repairs(conversation, reviewer, anchor, policy, *, mechanical):
    """The next input may change on failure. Checkpoints never receive behavioral credit."""
    from .hints import add_hints

    fixed_joint = policy.fixed_joint
    progress = policy.progress
    llm = conversation.agent.llm
    start = len(llm._dispatches)
    attempts = reviewer.attempts
    steps = []
    repeated = None
    imported = None
    while True:
        row = attempts[-1]
        # At most one extra screen. A setup failure in the final submission
        # can still be repaired without borrowing a model call from another arm.
        if progress and not imported and not row["behavioral_candidate"]:
            imported = try_import(reviewer, row)
            row = attempts[-1]
        if row["behavioral_candidate"]:
            anchor, stop = row, "behavioral"
            break
        if progress:
            anchor = checkpoint(anchor, row, stage=reviewer.output)
        evidence = repair_evidence(row, fixed_joint=fixed_joint)
        if not evidence:
            stop = "ineligible"
            break
        if len(llm._dispatches) >= llm._call_limit:
            stop = "budget_exhausted"
            break
        note = progress_note(attempts, anchor, stage=reviewer.output, retain_trigger=policy.retain_trigger,
                             fixed_joint=fixed_joint) if progress else {}
        if progress and evidence.get("exception") == "AttributeError":
            if blocked := blocked_access(row, (reviewer.output / row["artifact"]).read_bytes()):
                note["blocked_access"] = blocked
        if repeated and steps[-1].get("duplicate"):
            note["retry_duplicate"] = repeated
        resume = anchor if note.get("restore") else None
        step = _step(reviewer, row, evidence, after_import=mechanical and not steps,
                     prerequisites=policy.prerequisites, api_contracts=policy.api_contracts, resume=resume)
        restore = (reviewer.output / resume["artifact"]).read_bytes() if resume else None
        if progress:
            step["progress"] = note
            if imported and row["sha256"] == imported["output"]:
                step["setup_import"] = imported
            if instruction := final_guidance(evidence, llm._call_limit - len(llm._dispatches)):
                step["final_guidance"] = instruction
        add_hints(policy, step, reviewer=reviewer, row=row, resume=resume, evidence=evidence,
                  previous=steps[-1] if steps else None, conversation=conversation)
        prompt = repair_prompt(step, restore=restore)
        step["prompt_sha256"] = sha(prompt.encode())
        steps.append(step)
        before = len(llm._dispatches)
        reviewer.last_duplicate = None
        reviewer.last_trivial = None
        reviewer.reject_trivial = progress
        try:
            _retry_once(conversation, reviewer, prompt)
        except (LLMTimeoutError, LLMServiceUnavailableError, ConversationRunError) as exc:
            cause = exc.original_exception if isinstance(exc, ConversationRunError) else exc
            # A provider failure can consume a dispatch without producing a test.
            # Only preserve the checkpoint when no submission was appended.
            if len(llm._dispatches) != before + 1 or attempts[-1] is not row:
                raise
            if isinstance(cause, LLMTimeoutError):
                stop = "model_timeout"
            elif isinstance(cause, LLMServiceUnavailableError):
                error = conversation.agent._sdk_turns[-1].get("last_conversation_error", {})
                if error.get("category") != "provider_unavailable" or not error.get("event_id"):
                    raise
                stop = "provider_unavailable"
            else:
                raise
            step.update(calls=1, output=None)
            break
        finally:
            reviewer.reject_trivial = False
        step.update(calls=len(llm._dispatches) - before,
                    output=None if attempts[-1] is row else attempts[-1]["sha256"])
        if progress and step["calls"] == 1 and not step["output"] and reviewer.last_trivial:
            step["trivial"] = reviewer.last_trivial
            continue
        if (progress and step["calls"] == 1 and not step["output"] and reviewer.last_duplicate
                and not repeated and len(llm._dispatches) < llm._call_limit):
            repeated = step["duplicate"] = reviewer.last_duplicate
            continue
        if policy.joint_repair and step["calls"] == 1 and not step["output"]:
            from .joint_repair import rejected_submit

            turn = conversation.agent._sdk_turns[-1]
            first = turn["start_event_index"]
            events = conversation.state.events[first:first + turn["event_count"]]
            if invalid := rejected_submit([e.model_dump(mode="json", exclude_none=True) for e in events]):
                # The SDK may have tried a second call under the temporary
                # one-call ceiling. The rejected call remains fully charged.
                if llm._blocked_reason == "dispatch_limit" and len(llm._dispatches) < llm._call_limit:
                    llm._blocked_reason = None
                step["invalid_submission"] = invalid
                continue
        if step["calls"] != 1 or not step["output"]:
            stop = "no_new_submission"
            break
    restoration = None
    if policy.teardown and progress and stop == "budget_exhausted":
        from .teardown import proposal
        from ..tools.submission import SubmitTest

        failed = attempts[-1]
        proposed = proposal(reviewer.output, anchor, failed)
        if proposed and proposed[1]["output"] not in {a["sha256"] for a in attempts}:
            reviewer.limit = len(attempts) + 1
            reviewer(SubmitTest(source=proposed[0].decode(), behavior=failed["behavior"]))
            if attempts[-1] is not failed:
                restoration = proposed[1]
                if attempts[-1]["behavioral_candidate"]:
                    anchor, stop = attempts[-1], "behavioral"
    ledger = {**({"teardown": restoration} if restoration else {}),
              "action": "iterative", "mechanical": mechanical, "steps": steps, "stop": stop,
              "draft_dispatches": start, "extra_dispatches": len(llm._dispatches) - start,
              "attempts": [r["sha256"] for r in attempts], "anchor_sha256": anchor["sha256"]}
    if policy.branch_repair:
        from .branch_repair import branch_result

        for step in steps:
            if control := step.get("branch_control"):
                step["branch_result"] = branch_result(control, anchor)
    if imported:
        ledger["setup_import"] = imported
    path = reviewer.output / "draft-quality.json"
    write_json(path, ledger)
    return anchor, sha(path.read_bytes())
