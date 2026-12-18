"""One common test repair, before any arm receives coverage or reviewer feedback."""
import json

from ...artifacts import sha
from ...scoring.evaluation import screening_verdict
from ...observability import span
from ..prompts import shared_repair_guidance
from ..pipeline.runtime import run_turn


def repair_before_fork(conversation, reviewer, limit):
    llm = conversation.agent.llm
    initial_calls = len(llm._dispatches)
    original = next(iter(reviewer.attempts), None)
    repair = None
    status = "no_draft"
    if original is not None:
        status = "already_eligible"
        if not original["behavioral_candidate"]:
            # The initial submission was allowed limit-1 dispatches. Only one
            # dispatch may now be spent, even if most of that allowance is unused.
            reviewer.limit = 2
            llm._call_limit = min(limit, initial_calls + 1)
            llm._submit_only = True
            try:
                conversation.send_message(shared_repair_guidance())
                with span("agent.shared_repair", arm="draft"):
                    run_turn(conversation)
            finally:
                llm._submit_only = False
                llm._call_limit = limit
            if len(reviewer.attempts) == 2:
                repair = reviewer.attempts[1]
                status = "repaired" if repair["behavioral_candidate"] else "repair_ineligible"
            else:
                status = "repair_not_submitted"
    anchor = repair or original
    record = {"status": status, "dispatch_limit": limit, "draft_dispatches": initial_calls,
              "repair_dispatches": len(llm._dispatches) - initial_calls,
              "anchor_sha256": anchor["sha256"] if anchor else None,
              "anchor_behavioral_candidate": anchor["behavioral_candidate"] if anchor else None}
    for label, candidate in (("initial", original), ("repair", repair)):
        record[label + "_sha256"] = candidate["sha256"] if candidate else None
        record[label + "_behavioral_candidate"] = candidate["behavioral_candidate"] if candidate else None
        record[label + "_screening_verdict"] = screening_verdict(candidate) if candidate else None

    raw = (json.dumps(record, indent=2) + "\n").encode()
    (reviewer.output / "shared-repair.json").write_bytes(raw)
    return sha(raw)
