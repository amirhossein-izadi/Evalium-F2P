"""Run a predeclared writer matrix. A new invocation is always a new replicate."""
import json
from contextlib import ExitStack, closing
from pathlib import Path

from ...artifacts import sha, write_json
from ...config import matrix as config
from ...models.provider import ITERATIONS_PER_TURN, Provider
from ...models.usage import save_usage
from ..prompts import prompt_manifest
from ..revision.refinement import RefinementSettings
from . import checkpoints, draft, handoff, runtime
from .anchor import make_anchor
from .accounting import record_stage
from .plan import prepare_plan
from .submission import configure_writer


def implementation_pins():
    return {path.parent.name + "/" + path.name: sha(path.read_bytes()) for path in
            (Path(config.__file__), Path(checkpoints.__file__), Path(__file__).with_name("accounting.py"), Path(__file__))}


def resolve(row):
    plan = prepare_plan(
        flags=row.writer_interventions, protocol="matched", access=row.draft_access_context,
        dispatch_limit=row.calls_per_stage, draft_limit=row.calls_per_stage, direct=True,
        base_examples=row.base_examples, arms=row.arms, judge_provider=None, calibration_draft=None,
    )
    settings = RefinementSettings.for_plan(
        plan, contrast_mode="off", dispatch_limit=plan.limit, no_provider_reasoning=False,
        judge_provider=None, feedback_policy=row.feedback_policy, prompt_profile=row.prompt_profile,
    )
    prompts = prompt_manifest(row.prompt_profile, plan.protocol, False, draft_access_context=plan.access,
                              writer_interventions=plan.flags)
    return plan, settings, prompts


def _context(root, label, owner, plan, sandbox):
    stage = root / label / "draft"
    if label == owner:
        return draft.draft_context_options(plan, sandbox, stage)
    if not plan.access:
        return {}, None
    data = (root / owner / "draft/base-usage.json").read_bytes()
    (stage / "base-usage.json").write_bytes(data)
    return {"usage_context": json.loads(data)}, sha(data)


def _draft(node, plan, prompts, context, provider, preflight_head, publish):
    from ...agent import propose_draft

    source, reviewer = node.source, node.reviewer
    llm = source.agent.llm
    configure_writer(llm, plan.flags, no_provider_reasoning=False, limit=plan.limit)
    try:
        if not reviewer.attempts:
            if "phased_draft" in plan.flags and node.handoff is None:
                llm._stable_tools = prompts["stable_tools"]
                node.handoff, _ = handoff.investigate_plan(
                    source, reviewer.sandbox, context[0].get("usage_context"), reviewer.output, plan.flags)
                if node.handoff["status"] == "no_valid_plan":
                    return None
                publish("plan")
            draft.write_candidate(source, reviewer, plan, prompts, None, propose_draft, node.handoff,
                                  context=context)
            if not reviewer.attempts:
                return None
            publish("draft")
        if node.quality is None:
            node.quality = draft.improve_candidate(source, reviewer, plan.flags)
            publish("repair")
    finally:
        llm._stable_tools = False
        save_usage(source, provider, reviewer.output)
    candidate, quality_digest = node.quality
    return make_anchor(candidate, reviewer, plan, prompts, preflight_head=preflight_head,
                       evidence_router=None, conversation=source.id.hex, usage_digest=context[1],
                       quality_digest=quality_digest, repair_digest=None)


def generate_comparison(sandbox, provider, output: Path, *, manifest: config.WriterMatrix,
                        order=None, preflight_head=None):
    """Run one instance. Every refinement is independent, even when its anchor is shared."""
    from ...agent import _refine_independently

    paths = manifest.explain(order)
    children = checkpoints.consumers(paths)
    bindings = {"default": provider} if isinstance(provider, Provider) else dict(provider)
    rows = {row.label: row for row in manifest.variants}
    missing = {row.provider for row in rows.values()} - bindings.keys()
    if missing:
        raise ValueError(f"Unbound comparison providers: {sorted(missing)}")
    providers = {row.provider: bindings[row.provider] for row in rows.values()}
    specs = {name: resolve(rows[name]) for name in paths}
    root = output / "variants"
    manifest_path = output / "comparison-manifest.json"
    receipt_path = output / "comparison.json"
    if any(p.exists() or p.is_symlink() for p in (root, manifest_path, receipt_path, output / "experiment.json",
                                                  output / "design.json")):
        raise FileExistsError("Use a fresh comparison directory")
    declaration = {"study": manifest.model_dump(mode="json"), "order": list(paths), "owners": paths,
                   "instance": sandbox.case.instance.instance_id,
                   "providers": {name: {"model": p.model, "runtime": p.runtime_settings()}
                                 for name, p in providers.items()}}
    root.mkdir(parents=True)
    write_json(manifest_path, declaration)
    receipt = {"manifest_sha256": sha(manifest_path.read_bytes()), "implementation": implementation_pins(),
               "branches": {}, "logical_dispatches": 0, "physical_dispatches": 0}
    write_json(receipt_path, receipt)
    results = {name: {} for name in paths}
    pending = {}
    reviewers = {}
    for name, (plan, settings, prompts) in specs.items():
        directory = root / name / "draft"
        directory.mkdir(parents=True)
        write_json(directory / "prompt-manifest.json", prompts)
        reviewers[name] = settings.draft_reviewer(sandbox, directory, plan.flags)

    with ExitStack() as stack:
        for name, path in paths.items():
            row, reviewer = rows[name], reviewers[name]
            plan, settings, prompts = specs[name]
            model = providers[row.provider]
            directory = reviewer.output
            entry = receipt["branches"][name] = {"status": "blocked_by_prefix"}
            context = _context(root, name, path["context"], plan, sandbox)
            origin = path.get("plan", path["draft"])
            if origin == name:
                source = stack.enter_context(closing(runtime.create_conversation(
                    sandbox, model, directory, reviewer, study_manifest=prompts,
                    prompt_profile=row.prompt_profile, base_examples=plan.base_examples,
                    grounded_tools=plan.grounded, class_summaries=plan.adaptive, check_test=settings.check_test,
                    iterations_per_turn=max(ITERATIONS_PER_TURN, plan.limit),
                )))
                node = checkpoints.Checkpoint(source, reviewer, 0, None, None)
            elif name in pending:
                node = pending.pop(name)
            else:
                # A shared ancestor failed before the requested boundary. Never reroll it.
                failed = next(owner for owner in reversed(path.values()) if owner != name)
                parent = receipt["branches"][failed]
                inherited = parent.get("stages", {}).get("draft", {}).get("logical", parent.get("inherited", 0))
                entry.update(blocked_by=failed, inherited=inherited)
                receipt["logical_dispatches"] += inherited
                write_json(receipt_path, receipt)
                continue

            def publish(stage):
                entry.setdefault("boundaries", {})[stage] = {
                    "turns": len(node.source.agent._sdk_turns),
                    "dispatches": len(node.source.agent.llm._dispatches),
                    "events": len(node.source.state.events),
                }
                for child in children.get((name, stage), ()):
                    pending[child] = checkpoints.fork(stack, node, reviewers[child])

            entry.update(status="writing", conversation=node.source.id.hex, inherited=node.inherited)
            write_json(receipt_path, receipt)
            anchor = None
            with runtime.isolated_stage(directory):
                anchor = _draft(node, plan, prompts, context, model, preflight_head, publish)
            record_stage(directory, receipt, entry, node.inherited)
            entry.update(status="no_draft", snapshot=runtime.investigation_prefix(node.source))
            error = directory / "arm-error.json"
            if error.exists():
                entry["status"] = json.loads(error.read_bytes())["status"]
            if anchor:
                entry.update(status="refining", anchor_sha256=anchor.candidate["sha256"])
                write_json(receipt_path, receipt)
                results[name] = _refine_independently(row.arms, node.source, sandbox, model,
                                                      directory.parent, anchor, settings)
                entry["status"] = "generated" if all(results[name].values()) else "interrupted"
                for arm in row.arms:
                    record_stage(directory.parent / arm, receipt, entry)
            write_json(receipt_path, receipt)
    return results
