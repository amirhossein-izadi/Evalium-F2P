"""Check the follow-up decision against screening and the actual SDK user messages."""

from ..generation.revision.refinement_trial import continuation


def verify_continuation(arm, protocol, usage, attempts, traces):
    turns = usage["sdk_turns"]
    step = protocol["continuation"]
    requested = step["status"] == "requested"
    if len(turns) != 1 + requested or not 1 <= len(attempts) <= 2 + requested:
        raise ValueError("Inconsistent refinement turn history")
    used = step["dispatches_before"]
    count = usage["dispatch_count"]
    if (type(used) is not int or not 1 <= used <= count <= usage["dispatch_limit"]
            or (used < count) != requested):
        raise ValueError("Inconsistent refinement budget")
    expected = continuation(
        arm, attempts[:2], completed=step["status"] != "turn_stopped", used=used,
        ceiling=usage["dispatch_limit"], final_submission="final_submission" in protocol["writer_interventions"],
    )
    if step != expected:
        raise ValueError("Inconsistent refinement decision")
    prompts = [protocol["revision_prompt"]]
    if requested:
        prompts.append(step["prompt"])
    for turn, prompt in zip(turns, prompts, strict=True):
        cid = turn["conversation_id"]
        start = turn["start_event_index"]
        if cid != protocol["revision_conversation"] or start < 1:
            raise ValueError("Unexpected refinement conversation")
        message = traces[cid][start - 1].get("llm_message", {})
        if message.get("role") != "user" or [p.get("text") for p in message["content"]] != [prompt]:
            raise ValueError("Mismatched refinement prompt")
