"""Private SDK forks at declared boundaries, confined to a single comparison."""

from copy import deepcopy
from dataclasses import dataclass

from ...artifacts import sha, write_json
from . import runtime


@dataclass
class Checkpoint:
    source: object
    reviewer: object
    inherited: int
    handoff: dict | None
    quality: tuple | None


def fork(stack, parent, reviewer):
    """Continue the same logical draft budget and history, never a sibling's later work."""
    source = parent.source
    previous = source.agent.llm
    prefix = runtime.investigation_prefix(source)
    branch = stack.enter_context(runtime.fork_writer(source, prefix, reviewer, previous._validated_plan))
    model = branch.agent.llm
    # The SDK fork resets private transport state. Carry the exact charged
    # prefix, including reasoning continuity. Never serialize reasoning receipts.
    for attr in ("_dispatches", "_chat_dispatches", "_responses_dispatches", "_submission_recoveries",
                 "_reasoning_receipts", "_stable_tools", "_blocked_reason"):
        setattr(model, attr, deepcopy(getattr(previous, attr)))
    model.metrics.token_usages.extend(deepcopy(previous.metrics.token_usages))
    branch.agent._sdk_turns.extend(dict(turn, conversation_id=branch.id.hex)
                                   for turn in deepcopy(source.agent._sdk_turns))
    handoff = deepcopy(parent.handoff)
    if handoff:
        handoff["conversation"] = branch.id.hex
        write_json(reviewer.output / "handoff.json", handoff)

    old = parent.reviewer
    reviewer.attempts = deepcopy(old.attempts)
    reviewer.preview_cache = deepcopy(old.preview_cache)
    reviewer.previews = deepcopy(old.previews)
    if reviewer.previews:
        write_json(reviewer.output / "previews.json", reviewer.previews)
    if reviewer.attempts:
        for row in reviewer.attempts:
            data = (old.output / row["artifact"]).read_bytes()
            if sha(data) != row["sha256"]:
                raise ValueError("Shared submission changed before fork")
            (reviewer.output / row["artifact"]).write_bytes(data)
        reviewer.save_screening()
    if parent.quality and parent.quality[1]:
        data = (old.output / "draft-quality.json").read_bytes()
        if sha(data) != parent.quality[1]:
            raise ValueError("Shared repair evidence changed before fork")
        (reviewer.output / "draft-quality.json").write_bytes(data)
    return Checkpoint(branch, reviewer, len(previous._dispatches), handoff, deepcopy(parent.quality))


def consumers(paths):
    """Schedule each fork exactly once, at its deepest shared boundary."""
    children = {}
    for label, path in paths.items():
        for stage, owner in reversed(path.items()):
            if owner != label and stage != "context":
                children.setdefault((owner, stage), []).append(label)
                break
    return children
