"""Compare saved offline replays and both Docker controls, including raw evidence."""
import json
from hashlib import sha256
from pathlib import Path
import sys


def same(left, right):
    payload = left.read_bytes()
    if payload != right.read_bytes():
        raise ValueError(f"Different outputs: {left} and {right}")
    print(left.name, sha256(payload).hexdigest())
    return json.loads(payload)


def tool_digest(package, *, original):
    """Recompute source identity independently from the recorded manifest."""
    names = {
        "access_context.py": "generation/context/access_context.py",
        "runtime.py": "generation/pipeline/runtime.py",
        "request_policy.py": "models/request_policy.py",
    }
    if original:
        names = {name: "generation/" + name for name in names}
    names["issue_text.py"] = "environments/issue_text.py"
    for tool in (package / "generation/tools").glob("*.py"):
        names["tools/" + tool.name] = str(tool.relative_to(package))
    result = sha256()
    for key, name in sorted(names.items()):
        result.update(key.encode() + b"\0" + sha256((package / name).read_bytes()).digest())
    return result.hexdigest()


def compare_replay(root):
    base = root / "replay-base.json"
    work = root / "replay-work.json"
    if base.read_bytes() == work.read_bytes():
        return same(base, work)
    checkout = Path(__file__).resolve().parents[1]
    reference = checkout / ".git/r0-source/src/evalium"
    current = checkout / "src/evalium"
    before, after = (json.loads(path.read_bytes()) for path in (base, work))
    for record, source, original in ((before, reference, True), (after, current, False)):
        expected = tool_digest(source, original=original)
        for name, experiment in record["manifests"].items():
            if experiment["prompts"].pop("writer_tool_sha256") != expected:
                raise ValueError(f"Tool source mismatch: {source} / {name}")
        print("verified writer tools:", expected)
    if before != after:
        raise ValueError("Behavior, prompt assets or experiment settings changed")
    return after


def compare_observations(a, b, path=()):
    if type(a) is not type(b):
        raise ValueError(f"Type mismatch at {path}")
    if isinstance(a, dict) and a.keys() == b.keys():
        return sum(compare_observations(a[k], b[k], (*path, k)) for k in a)
    if isinstance(a, list) and len(a) == len(b):
        return sum(compare_observations(x, y, (*path, i)) for i, (x, y) in enumerate(zip(a, b)))
    if path and path[-1] == "seconds" and type(a) in (float, int) and min(a, b) >= 0:
        return int(a != b)
    if a != b:
        raise ValueError(f"Observation mismatch at {path}")
    return 0


def verify(root):
    replay = compare_replay(root)
    expected = {"validation": 8316, "orders": 14, "manifests": 12, "conversations": 10}
    if {k: len(v) for k, v in replay.items()} != expected:
        raise ValueError("Incomplete replay matrix for 8210cad")
    if sum(len(c["requests"]) for c in replay["conversations"]) != 35:
        raise ValueError("Unexpected number of model calls")
    roots = (root / "reference-v2", root / "refactor-v2")
    scores = same(*(p / "scores.json" for p in roots))
    if set(scores) != {"1921", "2931"}:
        raise ValueError("Missing public control")
    for number, score in scores.items():
        reports = [json.loads((p / number / "observations.json").read_bytes()) for p in roots]
        timings = compare_observations(*reports)
        report = reports[0]
        candidate, = report["candidates"]
        if not score["f2p"] or not score["p2p"] or len(report["variants"]) != 3:
            raise ValueError(f"Incomplete control: {number}")
        for variant in report["variants"]:
            result = candidate["variants"][variant["id"]]["outcome"]
            if variant["status"] != "calibrated" or result != score["outcomes"][variant["id"]]:
                raise ValueError(f"Invalid variant: {variant['id']}")
            if variant["role"] == "accepted_control" and result != "accepted":
                raise ValueError(f"Rejected alternative: {variant['id']}")
        print(number, "different durations:", timings, score["outcomes"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
