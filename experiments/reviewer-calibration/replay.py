"""Re-evaluate an existing freeze in a new directory with no model access."""
import argparse
import json
import shutil
from pathlib import Path

from evalium.experiment import evaluate_frozen, load_experiment
from evalium.results import compare_models
from evalium.study import read_frozen


def replay(plan_path, original, output, cache):
    plan, panels, manifest = load_experiment(plan_path)
    if json.loads((original / "experiment.json").read_text()) != manifest:
        raise ValueError("Generation manifest differs from the evaluation plan")
    entries = read_frozen(original / "frozen")
    summaries = {m.label: json.loads((original / "models" / m.label / "summary.json").read_text())
                 for m in plan.models}
    if output.resolve().is_relative_to(original.resolve()):
        raise ValueError("Use a sibling destination for the replay")
    expected = {(r["instance"], m.model, arm) for m in plan.models
                for r in summaries[m.label]["instances"] for arm, row in r["arms"].items()
                if row["status"] == "evaluated"}
    keys = {(r["instance"], r["model"], r["arm"]) for r in entries}
    if len(entries) != len(keys) or keys != expected:
        raise ValueError("Freeze inventory differs from evaluated generations")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("experiment.json", "images.json"):
        shutil.copy2(original / name, output / name)
    for name in ("frozen", "models"):
        shutil.copytree(original / name, output / name)
    report = {"models": summaries, "panels": {}, "paired_model_comparisons": compare_models(summaries)}
    assigned = {(instance, m.model, arm) for m in plan.models for instance in plan.instances
                for arm in summaries[m.label]["cohort"]["arms"]}
    return evaluate_frozen(plan, panels, output, cache, report, assigned == keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("verified.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(replay(args.plan, args.experiment, args.output, args.cache)["machine_stage"])
