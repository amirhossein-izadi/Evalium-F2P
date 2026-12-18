"""Run the writing stage and its shared repair within one conversation."""
import json

from ...artifacts import sha
from ...observability import span
from ...repository.patch_coordinates import source_patch
from ..prompts import render
from ..repair.policy import RuntimeRepair
from ...models.usage import save_usage
from .anchor import make_anchor
from .plan import DraftPlan
from .submission import configure_writer


def draft_context_options(plan, sandbox, directory):
    if not plan.base_examples or not (plan.access or plan.protocol == "historical"):
        return {}, None
    from ..context.writer_context import draft_context

    case = sandbox.case
    usage = draft_context(
        case.base, case.instance.issue, source_patch(case), sandbox.changed,
        head=case.head if plan.access else None, access_mode=plan.access,
        sandbox=sandbox, traced_setup="traced_setup" in plan.flags,
    )
    payload = (json.dumps(usage, indent=2, ensure_ascii=False) + "\n").encode()
    (directory / "base-usage.json").write_bytes(payload)
    return {"usage_context": usage}, sha(payload)


def _write(source, reviewer, plan, manifest, calibration, propose, investigation):
    llm = source.agent.llm
    sandbox = reviewer.sandbox
    explore = "explore_draft" in plan.flags
    llm._submit_only = plan.direct and not explore
    if explore:
        llm._draft_lookup_calls = plan.limit - 2
    try:
        if investigation is not None:
            from .handoff import submit_from_plan

            llm._stable_tools = manifest["stable_tools"]
            submit_from_plan(source, investigation["status"], plan.flags, None, investigation["limit"])
            return sha((reviewer.output / "base-usage.json").read_bytes())

        if calibration is not None:
            case = sandbox.case
            source.send_message(render("draft", issue=case.instance.issue, patch=source_patch(case))
                                + "\nFixed calibration draft:\n" + calibration.source)
            reviewer(calibration)
            return None

        options, digest = draft_context_options(plan, sandbox, reviewer.output)
        if "phased_draft" in plan.flags:
            from .handoff import investigate

            llm._submit_only = False
            llm._stable_tools = manifest["stable_tools"]
            investigate(source, sandbox, options.get("usage_context"), reviewer.output, plan.flags)
        else:
            if explore:
                options["lookup_calls"] = plan.limit - 2
            propose(source, sandbox, reviewer, direct=plan.direct and not explore, **options)
        return digest
    finally:
        # A fallback may already have closed the stable catalog. Never reopen it.
        if "stable_repair" not in plan.flags:
            llm._stable_tools = False
        llm._submit_only = False
        llm._draft_lookup_calls = None


def build_shared_draft(source, reviewer, provider, plan: DraftPlan, manifest, *,
                       calibration, propose, preflight_head, evidence_router, no_provider_reasoning,
                       investigation=None):
    llm = source.agent.llm
    configure_writer(llm, plan.flags, no_provider_reasoning=no_provider_reasoning,
                     limit=plan.limit - int(plan.shared_repair))
    quality_digest = repair_digest = None
    draft = None
    try:
        with span("agent.draft", arm="draft"):
            usage_digest = _write(source, reviewer, plan, manifest, calibration, propose, investigation)
        if "draft_quality" in plan.flags and reviewer.attempts:
            from ..repair.draft_quality import improve_with_policy

            draft, quality_digest = improve_with_policy(source, reviewer, RuntimeRepair.from_flags(plan.flags))
        if plan.shared_repair:
            from ..repair.shared_repair import repair_before_fork

            llm._call_limit = plan.limit
            repair_digest = repair_before_fork(source, reviewer, plan.limit)
    finally:
        llm._stable_tools = False
        save_usage(source, provider, reviewer.output)
    if not reviewer.attempts:
        return None
    if "draft_quality" not in plan.flags:
        draft = reviewer.attempts[-1]
    return make_anchor(
        draft, reviewer, plan, manifest, preflight_head=preflight_head, evidence_router=evidence_router,
        conversation=source.id.hex, usage_digest=usage_digest, quality_digest=quality_digest,
        repair_digest=repair_digest,
    )
