"""Seal and verify generated tests before any developer comparison."""
import json
from pathlib import Path

from ..artifacts import sha
from ..repository.case import Instance, available_cases


def freeze(paths: list[Path], output: Path, cache: Path = Path(".evalium-cache")):
    rows = []
    for source in paths:
        report_bytes = (source / "report.json").read_bytes()
        report = json.loads(report_bytes)
        generation = report.get("generation")
        if not generation:
            raise ValueError(f"Expected generation evidence at {source}")
        candidate = (source / "selected.py").read_bytes()
        if sha(candidate) != report["candidate_sha256"]:
            raise ValueError(f"Candidate hash mismatch at {source}")
        instance_id = report["instance"]
        if instance_id in available_cases():
            task = Instance.load(instance_id)
            expected = (task.base_commit, task.patch_sha256, task.dataset_revision)
        else:
            from ..orchestration.verified import DATASET_REVISION, load_public
            public, = load_public(cache, [instance_id])
            expected = public["base_commit"], sha(public["patch"].encode()), DATASET_REVISION
        provenance = report["base_commit"], report["patch_sha256"], report.get("dataset_revision", expected[2])
        if provenance != expected:
            raise ValueError(f"Generation revision mismatch at {source}")
        rows.append((report_bytes, candidate, generation, instance_id))
    keys = {(i, g["model"], g.get("arm", "guided" if g["guided"] else "baseline")) for _, _, g, i in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate instance, model, and arm")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for index, (report_bytes, candidate, generation, instance_id) in enumerate(rows, start=1):
        test_name = f"candidate-{index}.py"
        report_name = f"report-{index}.json"
        (output / test_name).write_bytes(candidate)
        (output / report_name).write_bytes(report_bytes)
        entries.append({
            "instance": instance_id, "model": generation["model"], "guided": generation["guided"],
            "arm": generation.get("arm", "guided" if generation["guided"] else "baseline"),
            "candidate": test_name, "candidate_sha256": sha(candidate),
            "report": report_name, "report_sha256": sha(report_bytes),
        })
    (output / "freeze.json").write_text(json.dumps(entries, indent=2) + "\n")


def read_frozen(root: Path):
    rows = json.loads((root / "freeze.json").read_text())
    if not rows:
        raise ValueError("Freeze manifest contains no generated tests")
    seen = set()
    for row in rows:
        key = (row["instance"], row["model"], row.get("arm", "guided" if row["guided"] else "baseline"))
        if key in seen:
            raise ValueError("Duplicate frozen instance, model, and arm")
        seen.add(key)
        for name in ("candidate", "report"):
            filename = row[name]
            path = root / filename
            if (Path(filename).name != filename or path.is_symlink() or not path.is_file()
                    or sha(path.read_bytes()) != row[f"{name}_sha256"]):
                raise ValueError(f"Frozen {name} failed verification")
        report = json.loads((root / row["report"]).read_bytes())
        generation = report.get("generation") or {}
        arm = "guided" if row["guided"] else "baseline"
        if (row["instance"] != report.get("instance") or
                row["candidate_sha256"] != report.get("candidate_sha256") or
                row["model"] != generation.get("model") or row["guided"] != generation.get("guided") or
                row.get("arm", arm) != generation.get("arm", arm)):
            raise ValueError("Frozen manifest disagrees with generation report")
    return rows
