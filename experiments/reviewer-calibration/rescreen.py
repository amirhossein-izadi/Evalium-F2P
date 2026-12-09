"""Sensitivity analysis for a worker correction, with fixed model outputs and selection rule."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from evalium.case import sha
from evalium.discrimination import discriminate
from evalium.evaluation import final_score
from evalium.generation.selection import select_candidate, target_recovery
from evalium.results import write_json
from evalium.study import freeze, read_frozen
from evalium.verified import load_public, prepare_verified


def rescreen(experiment, panel, output, cache):
    instance = json.loads(panel.read_bytes())["instance"]
    originals = [r for r in read_frozen(experiment / "frozen") if r["instance"] == instance]
    if {r["arm"] for r in originals} != {"baseline", "guided", "judge"}:
        raise ValueError("Requires all three original arms")
    row, = load_public(cache, [instance])
    output.mkdir(parents=True, exist_ok=False)
    before_after, paths = [], []
    for item in originals:
        old = json.loads((experiment / "frozen" / item["report"]).read_bytes())
        root = experiment / "models" / "deepseek" / instance
        arm = item["arm"]
        run = root / arm
        with prepare_verified(cache, row, pinned=old["image_id"], source=old["image_source"], policy="cached") as (_, sandbox, _):
            sandbox.native_panel = json.loads((root / "result.json").read_bytes())["panel"]
            history = json.loads((run / "screening.json").read_bytes())
            fresh = []
            for entry in history:
                candidate = (run / entry["artifact"]).read_bytes()
                if sha(candidate) != entry["sha256"]:
                    raise ValueError("Archived attempt digest mismatch")
                fresh.append({**entry, **sandbox.verify(candidate, repeats=2)})
            selected, reason = select_candidate(fresh, prefer_revision_on_tie=True)
            source = (run / selected["artifact"]).read_bytes()
            score = final_score(sandbox, source, audit=True)
            protocol = old["generation"]["protocol"]
            if fresh[0]["sha256"] != protocol["draft_sha256"]:
                raise ValueError("Unexpected shared draft")
            updated = {**old, "candidate_sha256": selected["sha256"], "score": score,
                       "draft_target_recovery": target_recovery(fresh[0], score, protocol),
                       "generation": {**old["generation"], "selected": selected["artifact"],
                                      "selection_reason": reason, "behavior": selected["behavior"]}}
            dest = output / arm
            dest.mkdir()
            (dest / "selected.py").write_bytes(source)
            write_json(dest / "report.json", updated)
            write_json(dest / "screening.json", fresh)
            paths.append(dest)
            before_after.append({"arm": arm, "before": old["candidate_sha256"], "after": selected["sha256"],
                                 "registered_attempts": [e["sha256"] for e in history],
                                 "behavioral_candidate": score["behavioral_candidate"], "p2p": score["p2p"]["passed"]})
    freeze(paths, output / "frozen", cache)
    write_json(output / "selection.json", before_after)
    return discriminate(SimpleNamespace(frozen=output / "frozen", panel=panel, output=output / "measured",
                                        developer_dataset=None, official=True, cache=cache))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("experiment", "panel", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(rescreen(args.experiment, args.panel, args.output, args.cache))
