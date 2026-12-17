"""Schedule independent free-model PRs; preserve every attempt for separate scoring."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic

from evalium.case import sha
from paired_writer import collect_revision


def timed_out(output):
    usage = json.loads((output / "usage.json").read_bytes())
    turns = usage["sdk_turns"]
    return (usage["dispatch_count"] == 1 and len(turns) == 1
            and turns[0].get("model_timeout") is True
            and turns[0].get("tool_actions") == {}
            and not (output / "candidate.py").exists())


def attempt(provider, output, prompt):
    output.mkdir()
    start = monotonic()
    try:
        data = collect_revision(provider, output, prompt)
    except Exception as exc:
        if not (output / "usage.json").exists():
            raise
        status = "timeout" if timed_out(output) else "failed"
        result = {"status": status, "error": type(exc).__name__}
    else:
        (output / "candidate.py").write_bytes(data)
        result = {"status": "delivered", "candidate_sha256": sha(data)}
    result.update(prompt_sha256=sha(prompt.encode()), seconds=round(monotonic()-start, 3),
                  timeout=provider.request_timeout_seconds)
    (output / "result.json").write_text(json.dumps(result))
    return result


def run_pairs(provider, pairs, *, workers=3, timeout=None, retry_timeout=None, retry_budget=1):
    """Each pair contains two ordered (fresh output path, prompt) tuples.

    Set deadlines per model before the experiment. Retry at most one request
    concurrently, in allocation order, using spare capacity after primary starts.
    Return both outcomes; primary failures always remain in the denominator.
    """
    pairs = list(pairs)
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("Expected two ordered arms per PR")
    paths = [Path(path).resolve() for pair in pairs for path, _ in pair]
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        raise ValueError("Each arm requires a distinct fresh directory")
    if type(retry_budget) is not int or retry_budget < 0:
        raise ValueError("Expected a nonnegative shared retry budget")
    if provider.reserved_dispatch_cost_usd(2 * len(pairs) + retry_budget) != 0:
        raise ValueError("Paired queue requires a free model")
    first = provider if timeout is None else replace(provider, request_timeout_seconds=timeout)
    retry = first if retry_timeout is None else replace(provider, request_timeout_seconds=retry_timeout)

    def run(pair):
        results = []
        for path, prompt in pair:
            path = Path(path)
            result = attempt(first, path, prompt)
            results.append({"primary": result})
        return results

    # Only the coordinator waits for ordered results. Pool workers take the
    # next PR immediately, even when a preceding pair is still running.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        primary = [pool.submit(run, pair) for pair in pairs]
        results = []
        for pair, job in zip(pairs, primary, strict=True):
            rows = job.result()
            results.append(rows)
            for (path, prompt), row in zip(pair, rows, strict=True):
                if row["primary"]["status"] != "timeout":
                    continue
                if not retry_budget:
                    row["recovery"] = {"status": "budget_exhausted"}
                    continue
                retry_budget -= 1
                row["recovery"] = pool.submit(attempt, retry, Path(path) / "retry", prompt).result()
    return results
