"""Collect one blind revision through the normal SDK agent, before separate grading."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from evalium.generation.runtime import create_conversation, run_turn
from evalium.generation.tools.feedback import Feedback
from evalium.generation.usage import save_usage


def collect_revision(provider, output: Path, prompt: str):
    """Use a fresh output directory and a self-contained, writer-visible prompt."""
    workspace = output / "evidence"
    workspace.mkdir()
    case = SimpleNamespace(base=workspace, head=workspace, instance=SimpleNamespace(context=[]))
    submissions = []

    def collect(action, conversation):
        submissions.append(action.source)
        return Feedback(payload="Received for separate evaluation.")

    with closing(create_conversation(SimpleNamespace(case=case), provider, output, collect,
                                     base_examples=False)) as conversation:
        model = conversation.agent.llm
        model._call_limit = 1
        model._submit_only = True
        model.evalium_recover_submissions = True
        model.evalium_single_submission = True
        try:
            conversation.send_message(prompt)
            run_turn(conversation)
        finally:
            save_usage(conversation, provider, output)
    if len(submissions) != 1:
        raise ValueError(f"Expected one validated submission, got {len(submissions)}")
    return submissions[0].encode()
