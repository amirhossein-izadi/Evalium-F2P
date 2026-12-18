"""Exclusive worker ownership and recovery of a persisted Verified cohort."""
import fcntl
import json
from contextlib import contextmanager
from contextvars import ContextVar

from ..artifacts import write_json
from ..generation.pipeline.diagnostics import INTERRUPTED_FORKS

_UNPAID_PHASES = {"prepare_environment", "preflight", "control"}
_RUNNER_FAILURES = {"timeout", "runner_error"}
# Snapshot build inputs and deterministic P2P selection affect measured outcomes.
EVIDENCE_SCHEMA = 20
_generation_boundary = ContextVar("evalium_generation_boundary", default=None)


def delivered(run):
    """Only an evaluated behavioral flip with a passing regression panel qualifies."""
    return (run.get("status") == "evaluated" and run.get("behavioral_candidate") is True
            and run.get("p2p") is True and run.get("stable_flip", True) is True
            and run.get("raw_flip", True) is True)


def protocol_revision(refinement, has_writer_settings):
    # Older plans retain their recorded revision and remain resumable.
    if refinement == "hardening":
        return 11
    return 9 if has_writer_settings or refinement == "repair_probe" else 8


@contextmanager
def track_generation(checkpoint):
    token = _generation_boundary.set(checkpoint)
    try:
        yield
    finally:
        _generation_boundary.reset(token)


def mark_generation_dispatch():
    checkpoint = _generation_boundary.get()
    if checkpoint is not None:
        checkpoint()


def _never_dispatched(record):
    return record.get("model_dispatch") == "pending" and not record.get("runs")


def retryable_before_generation(record):
    """Retry only failures recorded before the durable model-call boundary."""
    if record.get("phase") == "paired_generation":
        return _never_dispatched(record) and record.get("status") == "error"
    if record.get("phase") not in _UNPAID_PHASES or record.get("runs"):
        return False
    status = record.get("status")
    if status == "error":
        return True
    if status == "preflight_failed":
        return any(ob.get("status") in _RUNNER_FAILURES
                   for attempt in record.get("panel_attempts", []) for ob in attempt.get("observations", []))
    if status == "control_failed":
        control = record.get("control", {})
        p2p = control.get("p2p", {})
        observations = [*control.get("observations", []), *p2p.get("baseline", []), p2p.get("with_candidate") or {}]
        return any(ob.get("status") in _RUNNER_FAILURES for ob in observations)
    return False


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


def _restart_checkpoint(case_dir, record):
    history = case_dir / "restarts"
    history.mkdir(exist_ok=True)
    number = len(list(history.glob("checkpoint-*.json"))) + 1
    write_json(history / f"checkpoint-{number}.json", record)
    return history / f"generation-{number}"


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
    phase = record["phase"]
    if phase == "complete":
        return record
    if phase == "paired_generation":
        pair = case_dir / "pair.json"
        if pair.exists():
            result = json.loads(pair.read_text())
            if result["instance"] != record["instance"]:
                raise ValueError("Pair report has a different instance ID")
            if "comparison_sha256" in result:
                from ..cache import digest

                if result["comparison_sha256"] != digest(case_dir / "comparison.json"):
                    raise ValueError("Matrix receipt changed since scoring")
            runs = result["runs"]
            if [r.get("arm") for r in runs] != arms:
                raise ValueError("Pair report has different arms than the cohort")
            if any(r.get("instance", case_dir.name) != case_dir.name for r in runs):
                raise ValueError("Recovered arm belongs to another PR")
            # Pre-Verified local pairs stored only the two boolean outcomes.
            if "dataset_revision" not in record:
                runs = [dict(status="evaluated", **r) if "status" not in r
                        and type(r.get("p2p")) is bool and type(r.get("behavioral_candidate")) is bool
                        else r for r in runs]
            status = "partial_generation" if any(r.get("status") in INTERRUPTED_FORKS for r in runs) else "ready"
            record.update(phase="complete", status=status, runs=runs,
                          solved_by_arm={r["arm"]: delivered(r) for r in runs})
        elif _never_dispatched(record):
            history = _restart_checkpoint(case_dir, record)
            history.mkdir()
            stages = ("variants", "comparison.json", "comparison-manifest.json") if (
                case_dir / "variants").exists() else ("draft", *arms)
            for name in stages:
                stage = case_dir / name
                if stage.exists():
                    stage.rename(history / name)
            return None
        elif record.get("finished"):
            return record
        else:
            record["status"] = "interrupted_generation"
        from ..generation.pipeline.diagnostics import stage_failures

        if failures := stage_failures(case_dir, ["draft", *arms]):
            record["conversation_errors"] = failures
        record["finished"] = True
        write_json(path, record)
        return record
    if record.get("finished") and not retryable_before_generation(record):
        return record
    if phase not in _UNPAID_PHASES or record.get("runs") or any(
        (case_dir / name).exists() for name in ("pair.json", "draft", "variants", *arms)
    ):
        raise ValueError(f"Cannot establish that {case_dir.name} stopped before generation; refusing automatic retry")
    # Preparation and control replay make no model calls. Keep the abandoned
    # checkpoint as evidence before rematerializing this instance.
    _restart_checkpoint(case_dir, record)
    return None
