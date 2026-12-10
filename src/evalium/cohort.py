"""Exclusive worker ownership and recovery of a persisted Verified cohort."""
from contextlib import contextmanager
import fcntl
import json

from .artifacts import write_json


@contextmanager
def cohort_directory(output, resume, manifest_name="cohort.json"):
    if resume:
        if not (output / manifest_name).is_file():
            raise ValueError("Resume requires an existing cohort manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A worker already owns this cohort") from exc
        try:
            yield
        except Exception:
            # Release a new, empty destination after pre-run validation fails.
            if not resume and list(output.iterdir()) == [output / ".worker.lock"]:
                (output / ".worker.lock").unlink()
                output.rmdir()
            raise


def recovery_record(case_dir, arms):
    """Reuse completed work and preserve uncertain paid attempts for review."""
    path = case_dir / "result.json"
    if not path.exists():
        if case_dir.exists() and any(case_dir.iterdir()):
            raise ValueError(f"Unrecognized instance directory without a checkpoint: {case_dir.name}")
        return None
    record = json.loads(path.read_text())
    if record.get("instance") != case_dir.name:
        raise ValueError(f"Checkpoint has the wrong instance ID in {case_dir}")
    if record.get("finished") or record["phase"] == "complete":
        return record
    if record["phase"] == "paired_generation":
        pair = case_dir / "pair.json"
        if pair.exists():
            result = json.loads(pair.read_text())
            if result["instance"] != record["instance"]:
                raise ValueError("Pair report has a different instance ID")
            runs = result["runs"]
            if [r.get("arm") for r in runs] != arms:
                raise ValueError("Pair report has different arms than the cohort")
            record.update(phase="complete", status="ready", runs=runs,
                          solved_by_arm={r["arm"]: bool(r.get("behavioral_candidate") and r.get("p2p")) for r in runs})
        else:
            record["status"] = "interrupted_generation"
        record["finished"] = True
        write_json(path, record)
        return record
    # Preparation and control replay make no model calls. Keep the abandoned
    # checkpoint as evidence before rematerializing this instance.
    history = case_dir / "restarts"
    history.mkdir(exist_ok=True)
    write_json(history / f"checkpoint-{len(list(history.glob('checkpoint-*.json'))) + 1}.json", record)
    return None
