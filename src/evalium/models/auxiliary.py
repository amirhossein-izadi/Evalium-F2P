"""Hormouz decision and embedding clients used by optional research tools."""

import argparse
import json
import math
import sys
from pathlib import Path
from urllib.request import Request, build_opener

from ..orchestration.cohort import mark_generation_dispatch
from ..observability import span
from .provider import ENDPOINT, NoRedirect, credential

DECISION = "~typesafe/jev-latest"
EMBEDDING = "google/gemini-embedding-2"


def _post(path, payload, secrets=None):
    key = credential("HORMOUS_API_KEY", secrets)
    request = Request(
        ENDPOINT + path,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    operation = "embedding" if path == "/embeddings" else "decision"
    with span("auxiliary." + operation, model=payload["model"], dispatched=True) as fields:
        mark_generation_dispatch()
        with build_opener(NoRedirect()).open(request, timeout=30) as response:
            data = json.load(response)
        usage = data.get("usage") or {}
        for target, keys in (("input_tokens", ("input_tokens", "prompt_tokens")),
                             ("output_tokens", ("output_tokens", "completion_tokens")),
                             ("reported_cost_usd", ("cost",))):
            for key in keys:
                value = usage.get(key)
                if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                    fields[target] = value
                    break
        return data


def decide(state, questions, model=DECISION, secrets=None):
    result = _post(
        "/alpha/decisions",
        {"model": model, "state": state, "questions": questions},
        secrets,
    )
    if set(result["answers"]) != set(questions):
        raise ValueError("Decision response does not match the requested questions")
    return result


def embed(texts, model=EMBEDDING, secrets=None):
    if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Provide one or more nonempty strings")
    result = _post("/embeddings", {"model": model, "input": texts}, secrets)
    rows = sorted(result["data"], key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(texts))):
        raise ValueError("Embedding response does not match the inputs")
    vectors = [row["embedding"] for row in rows]
    if not vectors[0] or any(
        len(v) != len(vectors[0]) or not all(math.isfinite(x) for x in v)
        for v in vectors
    ):
        raise ValueError("Invalid embedding vectors")
    return {"model": result["model"], "usage": result.get("usage"), "vectors": vectors}


def main():
    parser = argparse.ArgumentParser(
        description="Read decision or embedding inputs as JSON from stdin."
    )
    parser.add_argument("operation", choices=("decide", "embed"))
    parser.add_argument("--model")
    parser.add_argument("--secrets-file", type=Path)
    args = parser.parse_args()
    data = json.load(sys.stdin)
    if args.operation == "decide":
        result = decide(
            data["state"], data["questions"], args.model or DECISION, args.secrets_file
        )
    else:
        result = embed(data, args.model or EMBEDDING, args.secrets_file)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
