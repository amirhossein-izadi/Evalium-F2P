"""Recover the recorded double-submit response on #24661 without a second draft request."""
import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

from litellm import ModelResponse
from openhands.sdk.llm import llm as sdk_transport

from evalium.case import sha
from evalium.experiment import run_experiment
from evalium.results import write_json

TARGET = "sympy__sympy-24661"
FINISHED = "sympy__sympy-15345"


def read(path):
    return json.loads(path.read_bytes())


def resume(original, output, cache, secrets):
    models = Path("models/deepseek")
    case = original / models / TARGET
    draft = case / "draft"
    record = read(case / "result.json")
    if record.get("error_type") != "ConversationRunError" or any((case / arm).exists() for arm in ("baseline", "guided", "judge")):
        raise ValueError("Only a failed draft with zero paid revisions can use this recovery")
    usage = read(draft / "usage.json")
    ledger, = usage["calls"]
    if usage["dispatch_count"] != 1 or not usage["usage_complete"]:
        raise ValueError("Expected one fully metered original draft response")
    events = [read(f) for f in sorted(draft.glob("trajectory/*/events/event-*.json"))]
    actions = [e for e in events if e["kind"] == "ActionEvent"]
    if (len(actions) != 2 or not all(e["tool_name"] == "submit_test" and e["llm_response_id"] == ledger["response_id"] for e in actions)
            or not any(e["kind"] == "ConversationErrorEvent" and "Feedback" in e["detail"] for e in events)):
        raise ValueError("Unexpected original draft conversation")
    candidate = json.loads(actions[0]["tool_call"]["arguments"])["source"].encode()
    if sha(candidate) != sha((draft / "candidate-1.py").read_bytes()):
        raise ValueError("Original submission differs from the screened draft")
    calls = [{"id": e["tool_call_id"], "type": "function", "function": {
        "name": e["tool_name"], "arguments": e["tool_call"]["arguments"]}} for e in actions]
    response = ModelResponse(id=ledger["response_id"], model=ledger["model"],
        choices=[{"message": {"role": "assistant", "content": None,
                              "reasoning_content": actions[0].get("reasoning_content"), "tool_calls": calls},
                  "finish_reason": "tool_calls"}], usage={"prompt_tokens": ledger["prompt_tokens"],
        "completion_tokens": ledger["completion_tokens"], "prompt_tokens_details": {"cached_tokens": ledger["cache_read_tokens"]},
        "completion_tokens_details": {"reasoning_tokens": ledger["reasoning_tokens"]}})
    output.mkdir(parents=True, exist_ok=False)
    (output / models).mkdir(parents=True)
    for path in ("experiment.json", "images.json", models / "cohort.json"):
        shutil.copy2(original / path, output / path)
    shutil.copytree(original / models / FINISHED, output / models / FINISHED)
    original_transport = sdk_transport.litellm_completion
    reused = False

    def transport(*args, **kwargs):
        nonlocal reused
        if reused:
            return original_transport(*args, **kwargs)
        if ([t["function"]["name"] for t in kwargs["tools"]] != ["submit_test"]
                or "parse_expr" not in str(kwargs["messages"])):
            raise ValueError("Unexpected first call during recovery")
        reused = True
        return response

    write_json(output / "recovery.json", {"instance": TARGET, "draft_response_reused": True,
               "original_draft_sha256": sha(candidate), "original_billed_dispatches": 1,
               "additional_paid_draft_dispatches": 0, "original_error": record["error_type"]})
    with patch.object(sdk_transport, "litellm_completion", transport):
        result = run_experiment(Path(__file__).with_name("verified.toml"), output, cache, secrets, True)
    if not reused or (output / models / TARGET / "draft/candidate-1.py").read_bytes() != candidate:
        raise ValueError("Recovered draft does not match archived generation")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--secrets-file", type=Path)
    args = cli.parse_args()
    raise SystemExit(resume(args.original, args.output, args.cache, args.secrets_file))
