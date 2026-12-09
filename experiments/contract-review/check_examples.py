"""Exercise the reviewer alone on two earlier, frozen drafts (development only)."""
import argparse
import json
from pathlib import Path

from evalium.case import sha
from evalium.generation.behavior_judge import review_draft
from evalium.generation.runtime import create_model
from evalium.generation.model import save_model_usage
from evalium.provider import Provider
from evalium.study import read_frozen
from evalium.verified import load_public


def check(frozen, cache, secrets, destination):
    rows = [r for r in read_frozen(frozen) if r["arm"] == "guided"]
    provider = Provider.load("opencode-go/deepseek-v4.1-flash", secrets)
    public = {r["instance_id"]: r for r in load_public(cache, [r["instance"] for r in rows])}
    destination.mkdir(parents=True, exist_ok=False)
    for row in rows:
        task = public[row["instance"]]
        source = (frozen / row["candidate"]).read_text()
        run = destination / row["instance"]
        run.mkdir()
        llm = create_model(provider)
        llm._call_limit = 1
        try:
            review = review_draft(llm, task["problem_statement"], task["patch"], source, contract=True)
            (run / "review.json").write_text(json.dumps({
                "instance": row["instance"], "draft_sha256": sha(source.encode()), **review,
            }, indent=2) + "\n")
        finally:
            save_model_usage(llm, provider, run, [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("frozen", "cache", "secrets", "destination"):
        parser.add_argument(arg, type=Path)
    options = parser.parse_args()
    check(**vars(options))
