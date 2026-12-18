"""Replay the two public Requests controls in Docker, without a writer or live service."""
import json
from pathlib import Path
import sys

import evalium
from evalium.case import Instance, prepare, sha
from evalium.discrimination.replay import measure
from evalium.sandbox import Sandbox


def evaluate(number, image, output):
    task = Instance.load(f"psf__requests-{number}")
    root = Path(evalium.__file__).resolve().parents[2]
    panel = root / "src/evalium/audit_panels" / task.instance_id / "panel.json"
    source, = (root / "examples" / f"requests-{number}").glob("test_*.py")
    stage = output / str(number)
    stage.mkdir(parents=True)
    candidate = source.read_bytes()
    (stage / source.name).write_bytes(candidate)
    entry = dict(instance=task.instance_id, candidate=source.name, candidate_sha256=sha(candidate),
                 report="control.json", arm="example")
    with prepare(root / ".evalium-cache", task) as case:
        box = Sandbox(case, image)
        metadata = dict(image_id=box.image, base_commit=task.base_commit, patch_sha256=task.patch_sha256)
        (stage / entry["report"]).write_text(json.dumps(metadata))
        report = measure(box, panel, stage, [entry])
    (stage / "observations.json").write_text(json.dumps(report, indent=2))
    row, = report["candidates"]
    ref = row["reference"]
    assert ref["behavioral_candidate"] and ref["p2p"]["passed"]
    assert len(report["variants"]) == 3 and all(v["status"] == "calibrated" for v in report["variants"])
    outcomes = {key: record["outcome"] for key, record in row["variants"].items()}
    assert len(outcomes) == 3
    assert all(outcomes[v["id"]] == "accepted" for v in report["variants"] if v["role"] == "accepted_control")
    return {
        **metadata, "candidate": sha(candidate), "panel": report["panel_sha256"], "verdict": ref["verdict"],
        "f2p": ref["behavioral_candidate"], "p2p": ref["p2p"]["passed"], "outcomes": outcomes,
        "lines": ref["changed_coverage"], "scopes": ref["coverage_scopes"],
    }


if __name__ == "__main__":
    print("source:", evalium.__file__, flush=True)
    output = Path(sys.argv[1])
    results = {}
    for number in map(int, sys.argv[3:]):
        results[number] = evaluate(number, sys.argv[2], output)
        print(number, results[number]["outcomes"], flush=True)
    (output / "scores.json").write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
