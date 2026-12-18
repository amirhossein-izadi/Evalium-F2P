"""A skipped revision must be provable from the shared draft and zero-use ledger."""

import json

from ..artifacts import sha
from ..generation.candidates.saturation import INTERVENTION, REASON, saturated, skipped_usage


def verify_skipped_stage(stage, protocol, usage):
    def read(path):
        return json.loads(path.read_bytes())

    draft = stage.parent / "draft"
    history = read(draft / "screening.json")
    original, = history
    report = read(stage / "report.json")
    generation = report["generation"]
    draft_usage = read(draft / "usage.json")
    model = draft_usage["model"]
    digest = original["sha256"]
    if (stage.name not in {"baseline", "guided"} or protocol["arm"] != stage.name
            or protocol["writer_interventions"] != [INTERVENTION] or protocol["skip_reason"] != REASON
            or "revision_conversation" in protocol or "revision_prompt" in protocol
            or usage != skipped_usage(model) or read(stage / "screening.json") != history
            or original["artifact"] != "candidate-1.py" or not saturated(original)
            or generation["arm"] != stage.name
            or draft_usage["sdk_turns"][-1]["conversation_id"] != protocol["draft_conversation"]
            or generation["prefer_revision_on_equal_coverage"] is not False
            or generation["selected"] != original["artifact"] or generation["model"] != model
            or generation["protocol"] != protocol or "selection_replays" in report
            or protocol["draft_sha256"] != digest or report["candidate_sha256"] != digest):
        raise ValueError("Unsubstantiated skipped refinement")
    for path in (draft / original["artifact"], stage / original["artifact"], stage / "selected.py"):
        if sha(path.read_bytes()) != digest:
            raise ValueError("Skipped refinement changed the shared candidate")
    if (stage / "trajectory").exists() or (stage / "previews.json").exists():
        raise ValueError("Unexpected activity in skipped refinement")
