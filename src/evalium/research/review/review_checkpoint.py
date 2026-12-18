"""Persist blind review calls without replaying a potentially paid dispatch."""

from contextlib import contextmanager
import fcntl
import json
import math

from ...artifacts import write_json
from ...orchestration.cohort import track_generation
from .packets import fingerprint

TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")


@contextmanager
def review_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".review.lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def reservation(provider, calls, budget):
    if budget is None:
        return None
    required = provider.reserved_dispatch_cost_usd(calls)
    if not math.isfinite(budget) or not math.isfinite(required) or not 0 <= required <= budget:
        raise ValueError("Semantic review reservation exceeds the configured budget")
    return required


def _tokens(llm):
    rows = getattr(getattr(llm, "metrics", None), "token_usages", []) or []
    return len(rows), {key: sum(getattr(row, key, 0) or 0 for row in rows) for key in TOKEN_FIELDS}


class ReviewJournal:
    """A checkpoint is scoped to one packet, reviewer, prompt set and transport."""

    def __init__(self, directory, identity, resume):
        self.path = directory / "judge-checkpoint.json"
        self.key = fingerprint(identity)
        self.records = {}
        self.reused = 0
        if self.path.exists():
            data = json.loads(self.path.read_bytes())
            digest = data.pop("sha256")
            if not resume or data["key"] != self.key or digest != fingerprint(data):
                raise ValueError("Semantic review checkpoint mismatch. Use a new output directory.")
            if data["pending"] is not None:
                raise ValueError("Interrupted judge dispatch. Refusing automatic retry of a possibly billed request.")
            self.records = data["records"]
        elif any((directory / name).exists() for name in ("judge-ballot.json", "judge-report.json")):
            raise ValueError("Existing review has no checkpoint. Use a new output directory.")

    def _persist(self, pending=None):
        data = {"key": self.key, "records": self.records, "pending": pending}
        write_json(self.path, {**data, "sha256": fingerprint(data)})

    def execute(self, llm, key, produce):
        if key in self.records:
            self.reused += 1
            return self.records[key]["result"]
        calls = len(llm._dispatches)
        count, tokens = _tokens(llm)
        llm._call_limit = calls + 1
        with track_generation(lambda: self._persist(pending=key)):
            result = produce()
        after, totals = _tokens(llm)
        self.records[key] = {
            "result": result, "dispatches": len(llm._dispatches) - calls,
            "usage_rows": after - count, "tokens": {k: totals[k] - tokens[k] for k in TOKEN_FIELDS},
        }
        self._persist()
        return result

    def usage(self):
        rows = self.records.values()
        totals = {k: sum(r["tokens"][k] for r in rows) for k in TOKEN_FIELDS}
        return {"reported_token_totals": totals, "dispatches": sum(r["dispatches"] for r in rows),
                "usage_complete": all(r["dispatches"] == r["usage_rows"] for r in rows),
                "reused_checkpoints": self.reused}
