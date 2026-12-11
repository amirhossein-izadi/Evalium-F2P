"""Derive the replication and context ablation plans from the recorded prior runs."""

import argparse
import json
from pathlib import Path

from evalium.artifacts import write_json
from evalium.case import sha
from evalium.experiment.manifest import Experiment


def _toml_value(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{name} = {_toml_value(item)}" for name, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml_value, value)) + "]"
    return json.dumps(value, ensure_ascii=False)


def prepare(root, output):
    source = root / "evalium2-groundedv3"
    control = root / "evalium2-routes"
    fields = Experiment.model_fields.keys()
    recorded, original = ({k: v for k, v in json.loads((run / "experiment.json").read_bytes()).items() if k in fields}
                          for run in (source, control))
    if (recorded.get("draft_access_context") != "grounded_v3" or original.get("draft_access_context") != "routes"
            or {**recorded, "draft_access_context": "routes"} != original
            or recorded.get("writer_interventions") or recorded.get("panels")):
        raise ValueError("Expected matched historical routes and grounded_v3 conditions")
    selection = (root / "selection.json").read_bytes()
    assigned = recorded["instances"]
    selected = json.loads(selection)["instances"]
    if len(selected) != 10 or len(assigned) != 10 or set(selected) != set(assigned):
        raise ValueError("Recorded manifest disagrees with the ten frozen PRs")
    pin_bytes = (source / "images.json").read_bytes()
    pins = json.loads(pin_bytes)
    if not set(assigned) <= pins.keys() or pins != json.loads((control / "images.json").read_bytes()):
        raise ValueError("Historical conditions have different or incomplete image pins")

    output.mkdir(parents=True, exist_ok=False)
    (output / "selection.json").write_bytes(selection)
    (output / "images.json").write_bytes(pin_bytes)
    conditions = {
        "routes": original,
        "grounded-v3": recorded,
        "grounded-v3-focused": {**recorded, "writer_interventions": ["focused_refinement"]},
        "grounded-v3-coverage-context": {**recorded, "writer_interventions": ["coverage_context"]},
    }
    for name, plan in conditions.items():
        manifest = Experiment.model_validate({**plan, "image_policy": "cached"}).model_dump(exclude_none=True)
        (output / f"{name}.toml").write_text("".join(f"{key} = {_toml_value(value)}\n" for key, value in manifest.items()))
    write_json(output / "design.json", {"instances": assigned, "selection_sha256": sha(selection),
                                        "image_pins_sha256": sha(pin_bytes), "conditions": list(conditions)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.prior_runs, args.output)
