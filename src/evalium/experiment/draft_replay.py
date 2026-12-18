"""Measure discarded drafts separately from the original experiment's arm scores."""

import json
import re
from pathlib import Path

from ..artifacts import sha
from ..scoring.evaluation import final_score
from ..generation.pipeline.diagnostics import stage_failures
from ..environments.images import reported_image_pin
from ..execution.sandbox import replay_deadline
from ..orchestration.verified import DATASET_REVISION, load_public, prepare_verified


def _candidate(stage, row):
    if not re.fullmatch(r"candidate-[1-9][0-9]*\.py", row["artifact"]):
        raise ValueError("Invalid anchor filename")
    path = stage / row["artifact"]
    if stage.is_symlink() or path.is_symlink():
        raise ValueError("Invalid anchor path")
    return path.read_bytes()


def interrupted_anchor(directory: Path, record: dict) -> bytes | None:
    """Only reuse the actual fork anchor, never choose a better draft in hindsight."""
    errors = record.get("conversation_errors") or {}
    if record.get("status") != "error" or len(errors) != 1:
        return None
    arm, failure = next(iter(errors.items()))
    if (arm not in {"baseline", "guided"}
            or failure.get("category") not in {"provider_unavailable", "provider_timeout"}):
        return None
    if (directory.name != record["instance"] or record.get("finished") is not True
            or stage_failures(directory, [arm]) != errors or not failure.get("dispatches")):
        raise ValueError("Unverified interruption")
    stage = directory / arm
    protocol = json.loads((stage / "protocol.json").read_bytes())
    attempts = json.loads((stage / "screening.json").read_bytes())
    drafts = json.loads((directory / "draft/screening.json").read_bytes())
    if not attempts or protocol.get("arm") != arm:
        raise ValueError("Missing fork anchor")
    anchor = attempts[0]
    source = _candidate(stage, anchor)
    digest = sha(source)
    if digest != protocol["draft_sha256"] or digest != anchor["sha256"]:
        raise ValueError("Fork anchor identity mismatch")
    if not any(row["sha256"] == digest and row["behavioral_candidate"] is anchor["behavioral_candidate"]
               and _candidate(directory / "draft", row) == source
               for row in drafts):
        raise ValueError("Fork anchor absent from draft ledger")
    return source if anchor["behavioral_candidate"] is True else None


def replay_interrupted_draft(directory: Path, cache: Path) -> dict:
    """Reverify in the original pinned environment without model calls or run writes."""
    raw = (directory / "result.json").read_bytes()
    record = json.loads(raw)
    result = {"instance": record["instance"], "original_result_sha256": sha(raw),
              "analysis": "posthoc_draft_only", "status": "no_eligible_anchor"}
    source = interrupted_anchor(directory, record)
    if source is None:
        return result
    public, = load_public(cache, [directory.name])
    if (record["dataset_revision"] != DATASET_REVISION or record["base_commit"] != public["base_commit"]
            or record["patch_sha256"] != sha(public["patch"].encode())):
        raise ValueError("Draft replay revision mismatch")
    with prepare_verified(cache, public, source=record["image_source"], policy="cached",
                          pinned=reported_image_pin([record])) as (_, box, options):
        from ..environments.evidence import replay_options

        if box.image != record["image_id"] or record["panel"] not in replay_options(box, options, [record]):
            raise ValueError("Draft replay environment mismatch")
        replay_deadline(box, [record])
        box.native_panel = record["panel"]
        result.update(status="replayed", candidate_sha256=sha(source), image_id=box.image,
                      score=final_score(box, source))
    return result


def main(argv=None):
    """Write one diagnostic bundle outside the study without granting either arm credit."""
    import argparse

    from ..artifacts import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Completed per-instance directory under models/<label>")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the study")
    args = parser.parse_args(argv)
    directory, output = args.case.resolve(), args.output.resolve()
    if directory.parent.parent.name != "models":
        parser.error("Expected a case under models/<label>")
    if output.is_relative_to(directory.parents[2]) or output.exists():
        parser.error("Use a fresh output directory outside the study")
    result = replay_interrupted_draft(directory, args.cache)
    output.mkdir(parents=True)
    if result["status"] == "replayed":
        raw = (directory / "result.json").read_bytes()
        source = interrupted_anchor(directory, json.loads(raw))
        if (sha(raw) != result["original_result_sha256"] or source is None
                or sha(source) != result["candidate_sha256"]):
            raise ValueError("Draft evidence changed during replay")
        (output / "draft.py").write_bytes(source)
    write_json(output / "diagnostic.json", result)


if __name__ == "__main__":
    main()
