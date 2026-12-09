"""Summarize the three preregistered development assignments, including unobserved runs."""
import argparse
import json
from pathlib import Path

from evalium.case import sha
from evalium.experiment import load_experiment
from evalium.paired_discrimination import compare_experiment


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def describe_draft(usage, screens, no_draft, initial_dispatches):
    # A provider tool request may still fail SDK validation. Only screening proves submission.
    first = (screens or [None])[0]
    dispatches = (usage or {}).get("chat_dispatches", [])[:initial_dispatches] if initial_dispatches is not None else []
    tools = [call.get("returned_tools") for call in dispatches]
    first_request = next((i for i, names in enumerate(tools, 1) if names and "submit_test" in names), None)
    if first_request and any(names is None for names in tools[:first_request - 1]):
        first_request = None
    return {
        "submitted": True if first else False if no_draft else None,
        "first_submit_request_dispatch": first_request,
        "first_screened_sha256": first["sha256"] if first else None,
        "first_screened_behavioral": first["behavioral_candidate"] if first else None,
        "dispatch_count": initial_dispatches,
        "dispatches": [{k: call.get(k) for k in ("purpose", "thinking", "finish_reason",
                                               "returned_tools", "completion_tokens", "reasoning_tokens")}
                       for call in dispatches],
    }


def summarize(root, manifest_path, thinking, output_cap):
    plan, _, registered = load_experiment(manifest_path)
    model, = plan.models
    instance, = plan.instances
    stages = ["draft", "baseline", "guided"] + (["judge"] if plan.judge else [])
    row = {"instance": instance, "model": model.model, "protocol": plan.refinement_protocol,
           "writer_thinking": thinking, "output_cap": output_cap, "missing": []}

    def artifact(directory, name):
        path = directory / name
        value = read(path)
        if value is None:
            row["missing"].append(str(path.relative_to(root)))
        return value

    assignment = artifact(root, "experiment.json")
    folder = root / "models" / model.label
    cohort = artifact(folder, "cohort.json")
    if assignment is not None and assignment != registered:
        raise ValueError(f"{root}: experiment differs from {manifest_path.name}")
    if cohort is None or assignment is None:
        return {**row, "status": "unobserved", "estimated_usd": None}
    settings = cohort.get("model_settings", {})
    if (cohort["model"] != model.model or cohort["instances"] != [instance] or cohort["arms"] != stages[1:]
            or cohort["protocol_revision"] != registered["protocol_revision"]
            or cohort["refinement_protocol"] != plan.refinement_protocol
            or cohort["budget_usd"] != model.budget_usd or settings.get("writer_thinking") != thinking
            or settings.get("output_cap") != output_cap or settings.get("input_cap") != 32768
            or settings.get("reasoning_effort") is not None):
        raise ValueError(f"{root}: cohort or effective settings differ from assigned condition")

    case = folder / instance
    result = artifact(case, "result.json") or {}
    if result and result["instance"] != instance:
        raise ValueError(f"{root}: case belongs to another PR")
    row["environment"] = {key: result.get(key) for key in ("base_commit", "patch_sha256", "image_id")}
    runs = {r["arm"]: r for r in result.get("runs", [])}
    if len(runs) != len(result.get("runs", [])) or runs.keys() - set(stages[1:]):
        raise ValueError(f"{root}: unexpected or duplicate arm")
    no_draft = bool(result.get("finished") and all(runs.get(arm, {}).get("status") == "no_shared_draft"
                                                  for arm in stages[1:]))
    usage = {}
    for stage in stages:
        if no_draft and stage != "draft":
            continue
        ledger = artifact(case / stage, "usage.json")
        if ledger and (ledger["model"] != model.model or ledger.get("writer_thinking") != thinking
                       or ledger.get("output_token_limit_per_call") != output_cap):
            raise ValueError(f"{root}/{stage}: usage belongs to another configuration")
        usage[stage] = ledger or {}
    row["stage_usage"] = {stage: {key: ledger.get(key) for key in ("dispatch_count", "usage_complete",
                            "estimated_cost_usd_without_cache_discount", "estimated_cost_usd_with_cache_rates")}
                          for stage, ledger in usage.items()}
    screens = read(case / "draft" / "screening.json") if no_draft else artifact(case / "draft", "screening.json")
    repair = artifact(case / "draft", "shared-repair.json") if plan.judge else None
    draft_calls = usage["draft"].get("dispatch_count")
    if plan.judge:
        draft_calls = (repair or {}).get("draft_dispatches")
    row["initial"] = describe_draft(usage["draft"], screens, no_draft, draft_calls)
    estimates = [ledger.get("estimated_cost_usd_without_cache_discount") for ledger in usage.values()]
    row["estimated_usd"] = sum(estimates) if all(x is not None for x in estimates) else None
    experiment = artifact(root, "results.json") or {}
    row["stage"] = experiment.get("stage")
    row["machine_stage"] = experiment.get("machine_stage")
    row["leakage_audit"] = experiment.get("leakage_audit", {}).get("status")
    row["arm_status"] = {a: runs.get(a, {}).get("status", "unobserved") for a in stages[1:]}
    row["f2p_and_compatibility"] = result.get("solved_by_arm", {})
    if plan.judge:
        row["shared_repair"] = repair
        if repair and screens and repair["initial_sha256"] != screens[0]["sha256"]:
            raise ValueError(f"{root}: repair disagrees with original draft")
        if repair and not no_draft:
            repair_hash = sha((case / "draft/shared-repair.json").read_bytes())
            for arm in stages[1:]:
                fork = artifact(case / arm, "protocol.json")
                if fork is not None and (fork.get("draft_sha256"), fork.get("shared_repair_sha256")) != (
                        repair["anchor_sha256"], repair_hash):
                    raise ValueError(f"{root}/{arm}: fork disagrees with shared repair")
        review = {} if no_draft else artifact(case / "judge", "behavior-review.json") or {}
        row["probe"] = {"status": review.get("status", "no_shared_draft" if no_draft else "unobserved"),
                        "reviewer_dispatches": 0 if no_draft else review.get("dispatches"),
                        "execution": review.get("execution", {}).get("status")}
        report = read(case / "judge/report.json")
        if report and report.get("instance") != instance:
            raise ValueError(f"{root}: judge report belongs to another PR")
        conversion = (report or {}).get("review_conversion", {})
        row["probe"]["selected_training_rival_outcome"] = conversion.get("selected_outcome")
        row["held_out"] = None
        if read(root / "frozen/freeze.json") is not None and read(root / "panels" / instance / "discrimination.json") is not None:
            pair = compare_experiment(root, manifest_path, model.label)["instances"][0]
            row["held_out"] = {key: pair[key] for key in ("arms", "variant_pairs", "direction")}
    terminal = row["machine_stage"] == "complete" or row["stage"] == "no_candidates"
    row["status"] = "observed" if result.get("finished") and terminal and not row["missing"] else "incomplete"
    return row


def compare_writer_settings(off, wide):
    # The two conditions change two knobs; only compare them as configurations.
    env = [row.get("environment", {}) for row in (off, wide)]
    if not all(all(record.get(k) for k in ("base_commit", "patch_sha256", "image_id")) for record in env):
        return {"status": "missing_environment"}
    if env[0] != env[1]:
        return {"status": "different_environment"}
    deliveries = [row.get("initial", {}).get("submitted") for row in (off, wide)]
    if None in deliveries:
        return {"status": "missing_delivery"}
    return {"status": "comparable", "django_off_submitted": deliveries[0], "django_wide_submitted": deliveries[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    plans = Path(__file__).resolve().parent
    conditions = (("django-off", "disabled", 1800), ("django-wide", "default", 4096), ("sympy", "disabled", 1800))
    for name, _, _ in conditions:
        parser.add_argument("--" + name, required=True, type=Path)
    args = vars(parser.parse_args())
    rows = {name: summarize(args[name.replace("-", "_")], plans / (name + ".toml"), thinking, limit)
            for name, thinking, limit in conditions}
    costs = [row["estimated_usd"] for row in rows.values()]
    print(json.dumps({"assigned": len(conditions), "conditions": rows,
                      "django_delivery": compare_writer_settings(rows["django-off"], rows["django-wide"]),
                      "estimated_total_usd_without_cache_discount": sum(costs) if None not in costs else None},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
