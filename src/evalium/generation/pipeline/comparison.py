"""Investigate once, then run each predeclared design with the same remaining budget."""
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from ...artifacts import sha, write_json
from ...config import comparison as config
from ...models.provider import ITERATIONS_PER_TURN
from ..prompts import prompt_manifest
from ..revision.refinement import RefinementSettings
from .draft import build_shared_draft, draft_context_options
from .plan import prepare_plan
from . import runtime


def implementation_pins():
    return {"config": sha(Path(config.__file__).read_bytes()), "pipeline": sha(Path(__file__).read_bytes())}


def comparison_plan(study, name=None):
    spec = study.settings(name)
    return prepare_plan(
        flags=spec["writer_interventions"], protocol=spec["refinement_protocol"], access=spec["draft_access_context"],
        dispatch_limit=study.calls_per_stage, draft_limit=study.calls_per_stage, direct=True,
        base_examples=spec["base_examples"], arms=("guided",), judge_provider=None, calibration_draft=None,
    )


def comparison_prompts(plan, profile):
    manifest = prompt_manifest(profile, plan.protocol, False, draft_access_context=plan.access,
                               writer_interventions=plan.flags)
    if not manifest["stable_tools"]:
        raise ValueError("Design comparison requires a stable tool catalog")
    return manifest


def _write_fork(branch, reviewer, provider, plan, manifest, preflight_head, record, entry):
    stage = reviewer.output
    draft = None
    with runtime.isolated_stage(stage):
        draft = build_shared_draft(
            branch, reviewer, provider, plan, manifest,
            calibration=None, propose=None, preflight_head=preflight_head, evidence_router=None,
            no_provider_reasoning=False, investigation=record,
        )
    usage = json.loads((stage / "usage.json").read_bytes())
    entry["draft_dispatches_including_plan"] = record["dispatches"] + usage["dispatch_count"]
    if reviewer.attempts:
        entry["first_sha256"] = reviewer.attempts[0]["sha256"]
    if draft is None:
        error = stage / "arm-error.json"
        entry["status"] = json.loads(error.read_bytes())["status"] if error.exists() else "no_draft"
    return draft


def compare_writers(sandbox, provider, output, study: config.DesignComparison, order, preflight_head, refine):
    order = study.execution_order(order)
    path = output / "comparison.json"
    manifest_path = output / "comparison-manifest.json"
    directory = output / "plan"
    for item in (directory, path, manifest_path, *(output / name for name in order)):
        if item.exists() or item.is_symlink():
            raise FileExistsError("Use a fresh output directory for each investigation")

    spec = study.settings()
    common = comparison_plan(study)
    settings = RefinementSettings.for_plan(
        common, contrast_mode=spec["contrast"], dispatch_limit=common.limit, no_provider_reasoning=False,
        judge_provider=None, feedback_policy=spec["feedback_policy"], prompt_profile=spec["prompt_profile"],
    )
    plans = {name: comparison_plan(study, name) for name in order}
    prompts = {name: comparison_prompts(plan, settings.prompt_profile) for name, plan in plans.items()}
    neutral = comparison_prompts(common, settings.prompt_profile)
    directory.mkdir(parents=True)
    write_json(manifest_path, {"study": study.model_dump(mode="json"), "order": order, "model": provider.model,
                               "instance": sandbox.case.instance.instance_id, "runtime": provider.runtime_settings()})
    receipt = {"manifest_sha256": sha(manifest_path.read_bytes()), "implementation": implementation_pins(),
               "branches": {}}
    write_json(path, receipt)
    results = {name: {} for name in order}
    with closing(runtime.create_conversation(
        sandbox, provider, directory, settings.draft_reviewer(sandbox, directory, common.flags),
        study_manifest=neutral, prompt_profile=settings.prompt_profile, base_examples=common.base_examples,
        grounded_tools=common.grounded, class_summaries=common.adaptive,
        iterations_per_turn=max(ITERATIONS_PER_TURN, common.limit),
    )) as source:
        options, _ = draft_context_options(common, sandbox, directory)
        record = runtime.run_investigation(source, sandbox, provider, directory, common, options["usage_context"])
        prefix = runtime.investigation_prefix(source)
        remaining = common.limit - record["dispatches"]
        receipt.update(prefix, investigation=record["status"],
                       handoff_sha256=sha((directory / "handoff.json").read_bytes()),
                       shared_dispatches=record["dispatches"], remaining=remaining, conversation=source.id.hex)
        write_json(path, receipt)
        if record["status"] == "no_valid_plan":
            return results

        base_usage = (directory / "base-usage.json").read_bytes()
        for name in order:
            stage = output / name / "draft"
            stage.mkdir(parents=True)
            write_json(stage / "prompt-manifest.json", prompts[name])
            (stage / "base-usage.json").write_bytes(base_usage)
            reviewer = settings.draft_reviewer(sandbox, stage, plans[name].flags)
            with runtime.fork_writer(source, prefix, reviewer, record["plan"]) as branch:
                entry = {"conversation": branch.id.hex, "anchor_sha256": None, "status": "writing"}
                receipt["branches"][name] = entry
                write_json(path, receipt)
                draft = _write_fork(branch, reviewer, provider, replace(plans[name], limit=remaining),
                                    prompts[name], preflight_head, record, entry)
                if draft is not None:
                    entry.update(anchor_sha256=draft.candidate["sha256"], status="refining")
                    write_json(path, receipt)
                    results[name] = refine(("guided",), branch, sandbox, provider, stage.parent, draft, settings)
                    entry["status"] = "guided_interrupted" if results[name]["guided"] is None else "generated"
                write_json(path, receipt)
    return results
