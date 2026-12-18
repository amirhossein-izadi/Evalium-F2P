"""Use the remaining shared budget to resolve successive execution blockers."""
import json
import tomllib
from importlib.resources import files

from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.llm.exceptions import LLMServiceUnavailableError, LLMTimeoutError

from ..artifacts import write_json
from ..case import sha
from .draft_quality import _retry_once, route_evidence
from .failure_repair import repair_evidence
from .prompts.rendering import draft_route_guidance
from .repair_progress import blocked_access, checkpoint, progress_note
from .tools.prerequisites import check_prerequisites
from .setup_import import try_import


def final_guidance(evidence, remaining):
    """Classify the real last dispatch before _retry_once caps the SDK turn."""
    if remaining != 1:
        return None
    if evidence["kind"] == "attribution" and evidence.get("exception") in {"TypeError", "AttributeError"}:
        return "last_attribution"
    if evidence.get("revision") == "head" and (
        evidence.get("status") == "load_error" or evidence["kind"] in {"import", "missing_binding", "storage"}
    ):
        return "last_setup"
    return None


def repair_prompt(step, *, restore=None):
    assets = files("evalium.generation.prompts")
    template = tomllib.loads(assets.joinpath("iterative_repair.toml").read_text())
    hints = tomllib.loads(assets.joinpath("failure_repair.toml").read_text())
    evidence = step["evidence"]
    parts = [template["iteration"]]
    if progress := step.get("progress"):
        policy = tomllib.loads(assets.joinpath("repair_progress.toml").read_text())
        parts = [policy["repair"], json.dumps(progress, sort_keys=True)]
        if not progress.get("restore"):
            if site := progress.get("repair_site"):
                parts.append(policy[site["kind"]])
            if info := step.get("setup_import"):
                parts.append(policy["explicit_import"].format(**info))
            if instruction := step.get("final_guidance"):
                parts.append(policy[instruction])
        if "joint" in step or "retry_invalid" in step or evidence["kind"] == "variable_assertion":
            rules = tomllib.loads(assets.joinpath("joint_repair.toml").read_text())
            if "retry_invalid" in step:
                fields = ", ".join(step["retry_invalid"]["fields"]) or "the tool arguments"
                parts.append(rules["retry"].format(fields=fields))
            if evidence["kind"] == "variable_assertion":
                if progress.get("retry_duplicate"):
                    parts.append(policy["duplicate"])
                rule = "revisit" if evidence["revision"] == "head" else "stabilize"
                parts.extend([rules[rule], json.dumps(evidence, sort_keys=True)])
                return "\n".join(parts)
        if "joint_mode" in step and step["joint_mode"] != "fixed":
            from .adaptive_joint import guidance

            adaptive = tomllib.loads(assets.joinpath("adaptive_joint.toml").read_text())
            if "branch_control" in step:
                from .branch_repair import branch_guidance

                rules = tomllib.loads(assets.joinpath("branch_repair.toml").read_text())
                parts.append(branch_guidance(step["branch_control"], rules))
            parts.extend(guidance(step, adaptive))
        elif "joint" in step:
            joint = step["joint"]
            for key, rule in (("check", "pair"), ("defaults", "defaults"), ("before_failure", "earlier"),
                              ("related", "related"), ("changed_from_first", "changed")):
                if joint.get(key):
                    parts.append(rules[rule].format(**joint))
        if blocked := progress.get("blocked_access"):
            parts.append(policy["blocked"])
            if blocked["in_finally"]:
                parts.append(policy["cleanup"])
        if progress.get("empty_test"):
            parts.append(policy["empty_test"])
        if progress.get("retry_duplicate"):
            parts.append(policy["duplicate"])
        if progress.get("retain_trigger"):
            parts.append(assets.joinpath("retain_trigger.md").read_text().strip())
        elif "runnable" in progress:
            parts.append(policy["runnable"])
        if progress.get("restore"):
            if restore is None or sha(restore) != progress["runnable"]:
                raise ValueError("missing or corrupted runnable checkpoint")
            parts.extend([policy["restore"], json.dumps(evidence, sort_keys=True), restore.decode()])
            if route := step.get("route"):
                parts += [draft_route_guidance(contracts="base_api_contracts" in route), json.dumps(route, sort_keys=True)]
            return "\n".join(parts)
        if "recurring_category" in progress:
            parts.append(policy["repeat"])
    if step["after_import"]:
        parts.append(template["imported"])
    route = step.get("route")
    if route is not None:
        parts += [draft_route_guidance(contracts="base_api_contracts" in route), json.dumps(route, sort_keys=True)]
    elif step.get("progress", {}).get("repair_site") and not step.get("observable"):
        parts.append(json.dumps(evidence, sort_keys=True))
    elif hint := step.get("observable"):
        rules = tomllib.loads(assets.joinpath("observable_repair.toml").read_text())
        parts.append(rules["repair"].format(**hint))
        if "producer_line" in hint:
            parts.append(rules["producer"].format(**hint))
        parts.extend([rules[hint["focus"]], json.dumps(evidence, sort_keys=True)])
    else:
        parts += [hints[evidence["kind"]], json.dumps(evidence, sort_keys=True)]
    if scope := step.get("oracle_scope"):
        from .prompts.rendering import handoff_message

        parts.extend(handoff_message("review_" + kind, line=line) for kind, line in scope.items())
    if probe := step.get("setup_probe"):
        scope = probe["scope"]
        parts.append(template["body_import" if scope == "body_import" else "probe"])
        if "registration_hint" in probe:
            parts.append(template["registration"])
        elif scope in {"import", "body_import"}:
            parts.append(template["imports"] if evidence["kind"] == "relative_import" else template["dependency"])
        observations = probe.get("observed", {})
        outcomes = {r["status"] for r in observations.values()}
        if outcomes == {"setup_ready"} and probe["omitted_guards"]:
            parts.append(template["bootstrap"])
        elif outcomes == {"setup_ready"} and scope == "fixture":
            parts.append(template["body"])
        elif observations.get("head", {}).get("status") == "fixture_failed":
            parts.append(template["fixture"])
        parts.append(json.dumps(probe, sort_keys=True))
    check = step.get("prerequisites")
    if check and check["status"] != "not_applicable":
        parts += [template["tool"], json.dumps(check, sort_keys=True)]
        if check["status"] == "observed_missing_command":
            parts.append(template["observed_missing_command"])
        blockers = {r.get("blocker") for r in check.get("observed", {}).values()}
        for blocker in ("transaction_conflict", "unavailable_fixture"):
            if blocker in blockers:
                parts.append(template[blocker])
    return "\n".join(parts)


def _step(reviewer, row, evidence, *, after_import, prerequisites, api_contracts, resume=None):
    step = {"input": row["sha256"], "evidence": evidence, "after_import": after_import}
    if resume or evidence["kind"] == "passes_both":
        route = route_evidence(reviewer.sandbox, resume or row)
        if route["status"] == "miss":
            if api_contracts:
                from .api_contracts import api_contracts as collect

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
    """The next input may change on failure. Checkpoints never receive behavioral credit."""
    fixed_joint = joint_repair and not adaptive_joint_repair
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
        note = progress_note(attempts, anchor, stage=reviewer.output, retain_trigger=retain_trigger,
                             fixed_joint=fixed_joint) if progress else {}
        if progress and evidence.get("exception") == "AttributeError":
            if blocked := blocked_access(row, (reviewer.output / row["artifact"]).read_bytes()):
                note["blocked_access"] = blocked
        if repeated and steps[-1].get("duplicate"):
            note["retry_duplicate"] = repeated
        resume = anchor if note.get("restore") else None
        step = _step(reviewer, row, evidence, after_import=mechanical and not steps,
                     prerequisites=prerequisites, api_contracts=api_contracts, resume=resume)
        restore = (reviewer.output / resume["artifact"]).read_bytes() if resume else None
        if progress:
            step["progress"] = note
            if imported and row["sha256"] == imported["output"]:
                step["setup_import"] = imported
            if instruction := final_guidance(evidence, llm._call_limit - len(llm._dispatches)):
                step["final_guidance"] = instruction
        if scoped_oracle and evidence["kind"] == "passes_both":
            from .oracle_scope import scope_sites

            if sites := scope_sites(reviewer.output, row):
                step["oracle_scope"] = sites
        if observable_repair and restore is None:
            from .observable_repair import observable_hint

            if hint := observable_hint(reviewer.output, row, evidence):
                step["observable"] = hint
        if joint_repair:
            from .joint_repair import joint_hint

            if steps and "invalid_submission" in steps[-1]:
                step["retry_invalid"] = steps[-1]["invalid_submission"]
            if hint := joint_hint(reviewer.output, attempts[0], resume or row, step.get("observable"),
                                  evidence=evidence if fixed_joint else None):
                step["joint"] = hint
            if adaptive_joint_repair:
                from .adaptive_joint import repair_mode
                from .branch_repair import branch_control

                if branch_repair and (control := branch_control(step, resume or row, conversation.state.events)):
                    step["branch_control"] = control
                    step["joint_mode"] = "opposite"
                else:
                    step["joint_mode"] = "fixed" if branch_repair and not step.get("retry_invalid") else repair_mode(step)
        if setup_probe and restore is None:
            from .tools.setup_probe import inspect_setup

            source = (reviewer.output / row["artifact"]).read_bytes()
            if sha(source) != row["sha256"]:
                raise ValueError("setup source digest mismatch")
            probe = inspect_setup(reviewer.sandbox, source.decode(), evidence, row["observations"])
            if probe:
                step["setup_probe"] = probe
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
        if joint_repair and step["calls"] == 1 and not step["output"]:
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
    if teardown and progress and stop == "budget_exhausted":
        from .teardown import proposal
        from .tools.submission import SubmitTest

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
    if branch_repair:
        from .branch_repair import branch_result

        for step in steps:
            if control := step.get("branch_control"):
                step["branch_result"] = branch_result(control, anchor)
    if imported:
        ledger["setup_import"] = imported
    path = reviewer.output / "draft-quality.json"
    write_json(path, ledger)
    return anchor, sha(path.read_bytes())
