"""Durable lifecycle records, isolated from prompts, code and evaluator evidence."""
from collections import Counter, deque
from contextlib import closing, contextmanager
from contextvars import ContextVar
import fcntl
import hashlib
import json
from pathlib import Path
import resource
import secrets
import shutil
import sys
import sqlite3
import time

_active = ContextVar("evalium_active_trace", default=None)
DATABASE = Path("telemetry") / "traces.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    id TEXT PRIMARY KEY, trace TEXT NOT NULL, parent TEXT, name TEXT NOT NULL,
    start_ns INTEGER NOT NULL, end_ns INTEGER, state TEXT NOT NULL, attrs TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS spans_trace ON spans(trace, start_ns);
"""
# Only operational metadata may cross the optional export boundary.
FIELDS = frozenset("""
model instance arm phase mode revision action image_id resumed assigned outcome error_type purpose
dispatched estimated_input_tokens input_tokens output_tokens cache_read_tokens cache_write_tokens
estimated_cost_usd estimated_input_usd estimated_output_usd reported_cost_usd reasoning_tokens block_reason behavioral_candidate p2p verdict source_cache_hit source policy worker_sha256 disk_free_bytes worker_cpu_ms worker_peak_rss_bytes
""".split())


def metadata(values):
    return {k: v for k, v in values.items() if k in FIELDS and type(v) in (str, int, float, bool)}


def read_db(root):
    path = (Path(root) / DATABASE).resolve()
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)


def capture_trace():
    return _active.get()


@contextmanager
def attach_trace(context):
    token = _active.set(context)
    try:
        yield
    finally:
        _active.reset(token)


def worker_digest():
    root = Path(__file__).resolve().parents[1]
    result = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".py", ".json", ".patch"} and path.is_file():
            result.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


@contextmanager
def recording(root, *, resumed=False, assigned=0):
    """Call under the experiment lock. A resume starts a new trace in the same journal."""
    db = Path(root) / DATABASE
    db.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        if resumed:
            conn.execute("UPDATE spans SET state='interrupted' WHERE state='open'")
        conn.commit()
    token = _active.set((db, secrets.token_hex(16), None, {}))
    try:
        with span("experiment", resumed=resumed, assigned=assigned, worker_sha256=worker_digest()) as attrs:
            yield attrs
    finally:
        _active.reset(token)


@contextmanager
def span(name, **values):
    current = _active.get()
    attrs = metadata(values)
    if current is None:
        yield attrs
        return
    db, trace, parent, inherited = current
    ident = secrets.token_hex(8)
    attrs = {**inherited, **attrs}
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT INTO spans VALUES (?,?,?,?,?,NULL,'open',?)",
                     (ident, trace, parent, name, time.time_ns(), json.dumps(attrs)))
        conn.commit()
    context = {k: v for k, v in attrs.items() if k in {"model", "instance", "arm"}}
    token = _active.set((db, trace, ident, context))
    measure = name in {"experiment", "instance", "image.resolve"}
    cpu = time.process_time_ns() if measure else 0
    state = "ok"
    try:
        yield attrs
    except BaseException as exc:
        attrs["error_type"] = type(exc).__name__
        state = "error"
        raise
    finally:
        _active.reset(token)
        if measure:
            attrs["worker_cpu_ms"] = (time.process_time_ns() - cpu) / 1e6
            attrs["disk_free_bytes"] = shutil.disk_usage(db.parent).free
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            attrs["worker_peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("UPDATE spans SET end_ns=?, state=?, attrs=? WHERE id=?",
                         (time.time_ns(), state, json.dumps(metadata(attrs)), ident))
            conn.commit()


def update_active(**fields):
    """Persist dispatch intent before the provider call so abrupt exits retain attribution."""
    current = _active.get()
    if current and current[2]:
        db, _, ident, _ = current
        with closing(sqlite3.connect(db)) as conn:
            attrs = json.loads(conn.execute("SELECT attrs FROM spans WHERE id=?", (ident,)).fetchone()[0])
            attrs.update(metadata(fields))
            conn.execute("UPDATE spans SET attrs=? WHERE id=?", (json.dumps(attrs), ident))
            conn.commit()


def status(root, *, timeline=False, instance=None):
    """Snapshot active work and observed provider usage for the entire run, including resumes."""
    def read_rows():
        with closing(read_db(root)) as conn:
            conn.row_factory = sqlite3.Row
            yield from conn.execute("SELECT * FROM spans ORDER BY start_ns")
    tokens = Counter()
    models = {}
    provider_errors = Counter()
    tool_errors = Counter()
    cache_known = Counter()
    costs = Counter()
    auxiliary_calls = Counter()
    jobs = Counter()
    calls = Counter()
    open_spans = []
    issues = deque(maxlen=10)
    observations = Counter()
    history = []
    counts = Counter()
    attempts = set()
    last = None
    for row in read_rows():
        attrs = json.loads(row["attrs"])
        if instance and attrs.get("instance") != instance:
            continue
        attempts.add(row["trace"])
        counts[row["name"]] += 1
        last = max(last or 0, row["end_ns"] or row["start_ns"])
        duration = (row["end_ns"] - row["start_ns"]) / 1e6 if row["end_ns"] else None
        item = {"operation": row["name"], "state": row["state"], **attrs, "duration_ms": duration}
        if timeline:
            history.append({**item, "trace_id": row["trace"], "span_id": row["id"], "parent_id": row["parent"],
                            "start_ns": row["start_ns"]})
        if row["state"] == "open":
            open_spans.append({**item, "elapsed_s": round((time.time_ns() - row["start_ns"]) / 1e9, 3)})
        if row["state"] in {"interrupted", "error"} or attrs.get("outcome") in {"error", "timeout", "runner_error", "preflight_failed", "no_preexisting_test_found", "control_failed", "interrupted_generation"}:
            issues.append(item)
        if row["name"].startswith("tool.") and row["state"] == "error":
            tool_errors[(row["name"], attrs.get("error_type", "unknown"))] += 1
        if row["name"] == "sandbox.observe" and "outcome" in attrs:
            observations[attrs["outcome"]] += 1
        if row["name"] == "instance" and "outcome" in attrs:
            jobs[attrs["outcome"]] += 1
        if row["name"].startswith("auxiliary."):
            auxiliary_calls[row["name"].split(".", 1)[1]] += 1
            if "reported_cost_usd" in attrs:
                costs["auxiliary_reported_usd"] += attrs["reported_cost_usd"]
            else:
                auxiliary_calls["without_reported_cost"] += 1
        if row["name"] == "llm.call":
            if "reported_cost_usd" in attrs:
                costs["llm_reported_usd"] += attrs["reported_cost_usd"]
            elif attrs.get("dispatched"):
                calls["without_reported_cost"] += 1
            if attrs.get("purpose") == "compaction":
                calls["compaction"] += 1
            if "estimated_cost_usd" in attrs:
                costs["llm_estimated_usd"] += attrs["estimated_cost_usd"]
            elif attrs.get("dispatched"):
                calls["without_estimated_cost"] += 1
            calls["started"] += 1
            if row["state"] == "error" and attrs.get("dispatched"):
                provider_errors[attrs.get("error_type", "unknown")] += 1
            if attrs.get("dispatched"):
                calls["dispatched"] += 1
                model = models.setdefault(attrs.get("model", "unknown"), Counter())
                model["dispatches"] += 1
                if "estimated_cost_usd" in attrs:
                    model["estimated_cost_usd"] += attrs["estimated_cost_usd"]
                    model["estimated_cost_calls"] += 1
                if "reported_cost_usd" in attrs:
                    model["reported_cost_usd"] += attrs["reported_cost_usd"]
                    model["reported_cost_calls"] += 1
                if "input_tokens" in attrs:
                    model["peak_input_tokens"] = max(model["peak_input_tokens"], attrs["input_tokens"])
                for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"):
                    if key in attrs:
                        model[key] += attrs[key]
                        model[key + "_measured_calls"] += 1
                if "input_tokens" not in attrs or "output_tokens" not in attrs:
                    calls["without_complete_usage"] += 1
                else:
                    # Missing cache metadata is unknown, never zero. Reasoning
                    # belongs to output and must not be added a second time.
                    read, write = attrs.get("cache_read_tokens"), attrs.get("cache_write_tokens")
                    if read is None or write is None:
                        cache_known["missing_cache_calls"] += 1
                    elif min(read, write) < 0 or read + write > attrs["input_tokens"]:
                        cache_known["inconsistent_cache_calls"] += 1
                    else:
                        cache_known.update(measured_calls=1, cache_read=read, cache_write=write,
                                           uncached=attrs["input_tokens"] - read - write,
                                           output=attrs["output_tokens"])
            if attrs.get("block_reason"):
                calls["blocked"] += 1
            for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"):
                if key in attrs:
                    tokens[key] += attrs[key]
    # The lock reports ownership on the worker filesystem even if the last span
    # never closed. PID reuse and long image pulls cannot masquerade as liveness.
    lock_path = Path(root) / ".worker.lock"
    owned = None
    if lock_path.is_file():
        with lock_path.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                owned = False
            except BlockingIOError:
                owned = True
    return {**({"timeline": history} if timeline else {}), "attempts": len(attempts), "spans": sum(counts.values()),
            "model_usage": {key: dict(value) for key, value in models.items()},
            "worker_lock_held": owned, "operations": dict(counts), "disk_free_bytes": shutil.disk_usage(root).free,
            "open_spans": open_spans, "instance_outcomes": dict(jobs), "sandbox_outcomes": dict(observations),
            "tool_errors": [{"operation": tool, "error_type": cause, "count": count}
                            for (tool, cause), count in sorted(tool_errors.items())],
            "llm_dispatch_errors": dict(provider_errors), "cache_breakdown": dict(cache_known),
            "llm_calls": dict(calls), "auxiliary_calls": dict(auxiliary_calls), "costs": dict(costs), "reported_tokens": dict(tokens), "last_issues": list(issues),
            "last_activity_ns": last}

def execution_summary(root):
    """Operational counts over all attempts, separate from frozen PR verdicts."""
    snapshot = status(root)
    return {key: snapshot[key] for key in (
        "llm_calls", "llm_dispatch_errors", "tool_errors", "cache_breakdown",
        "reported_tokens", "model_usage", "costs", "sandbox_outcomes", "instance_outcomes",
    )}
