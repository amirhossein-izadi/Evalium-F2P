"""Independent human-only observations after terminal generation failures."""

import json
from pathlib import Path

from ..artifacts import sha, write_json
from ..environments.images import reported_image_pin
from .freeze import read_frozen
from .study import compare_instance, developer_rows
from ..orchestration.verified import DATASET_REVISION, load_public, prepare_verified


def _load(path):
    return json.loads(path.read_bytes())


def _failed_records(root, instance, labels, public, image):
    records = []
    for label in labels:
        if not label or Path(label).name != label or label == "..":
            raise ValueError("Invalid model label")
        record = _load(root / "models" / label / instance / "result.json")
        if not (record.get("finished") is True and record.get("phase") == "paired_generation"
                and record.get("status") == "error" and record.get("runs") == []
                and record.get("model_dispatch") == "started" and record.get("panel")
                and [o["status"] for o in record["preflight"]] == ["passed", "passed"]):
            raise ValueError("Requires terminal generation failure after successful preflight")
        if (record["instance"] != instance or record["dataset_revision"] != DATASET_REVISION
                or record["base_commit"] != public["base_commit"]
                or record["patch_sha256"] != sha(public["patch"].encode())
                or record["image_source"] != "published"
                or record["image_id"] != image["image_id"]
                or record.get("image_manifest_digest") != image.get("manifest_digest")
                or (records and records[0]["panel"] != record["panel"])):
            raise ValueError("Failed generation provenance mismatch")
        records.append(record)
    return records


def backfill(root: Path, instance: str, cache: Path, output: Path):
    """Leave the freeze, generated scores and experiment directory untouched."""
    if output.resolve().is_relative_to(root.resolve()) or output.exists():
        raise ValueError("Use a fresh output outside the source experiment")
    results = _load(root / "results.json")
    if (results.get("machine_stage") not in {"complete", "complete_with_gaps"}
            or results.get("pre_generation_retries_pending")
            or results.get("stage") == "awaiting_pre_generation_retry"):
        raise ValueError("Generation must be closed before developer access")
    spec = _load(root / "experiment.json")
    labels = [m["label"] for m in spec["models"]]
    if (not labels or spec["instances"].count(instance) != 1 or spec["dataset_revision"] != DATASET_REVISION
            or spec["compare_originals"] is not True or spec["image_source"] != "published"):
        raise ValueError("Requires assigned Verified instance with developer comparison enabled")
    frozen = root / "frozen"
    existing = _load(root / "developer/comparison.json")
    if any(row["instance"] == instance for row in read_frozen(frozen) + existing):
        raise ValueError("Instance already frozen or compared")
    public, = load_public(cache, [instance])
    records = _failed_records(root, instance, labels, public, _load(root / "images.json")[instance])
    original, = developer_rows(cache / "verified.parquet", [instance])
    with prepare_verified(cache, public, pinned=reported_image_pin(records)) as (_, sandbox, options):
        from ..environments.evidence import replay_options
        from ..execution.sandbox import replay_deadline

        replay_deadline(sandbox, records)
        panel = records[0]["panel"]
        if panel not in replay_options(sandbox, options, records) or sandbox.image != records[0]["image_id"]:
            raise ValueError("Cannot reproduce recorded image and preflight panel")
        sandbox.native_panel = panel
        comparison = compare_instance(frozen, (), original, sandbox, panel)
    result = {"scope": "developer_only_after_generation_failure",
              "source_freeze_sha256": sha((frozen / "freeze.json").read_bytes()),
              "dataset_revision": DATASET_REVISION, "base_commit": public["base_commit"],
              "patch_sha256": records[0]["patch_sha256"], "models": labels,
              "comparison": comparison}
    output.mkdir(parents=True)
    write_json(output / "developer-only.json", result)
    return result
