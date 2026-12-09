"""Score an additional labeled panel against already frozen study candidates."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from run import ROOT, public_instance

from evalium.case import prepare, sha
from evalium.discrimination import measure
from evalium.results import write_json
from evalium.sandbox import Sandbox
from evalium.study import read_frozen
from evalium.verified import load_public


@contextmanager
def evidence(study, design_file, name):
    if study.is_dir():
        yield json.loads((study / "design.json").read_bytes()), study / name / "frozen"
        return
    if not design_file:
        raise ValueError("An exported result requires its original --design")
    result = json.loads(study.read_bytes())
    data = design_file.read_bytes()
    if sha(data) != result["design_sha256"]:
        raise ValueError("Design differs from the exported study")
    case = result["cases"][name]
    entries = case["freeze_manifest"]
    with TemporaryDirectory(prefix="evalium-replay-") as directory:
        root = Path(directory)
        for item in entries:
            row = case["arms"][item["arm"]]
            for field, content in (
                ("report", row["frozen_report_text"]),
                ("candidate", row["source"]),
            ):
                filename = item[field]
                if Path(filename).name != filename:
                    raise ValueError("Unsafe freeze manifest filename")
                (root / filename).write_bytes(content.encode())
        write_json(root / "freeze.json", entries)
        yield json.loads(data), root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--cache", default=ROOT / ".evalium-cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    name = json.loads(args.panel.read_bytes())["instance"]
    with evidence(args.study, args.design, name) as (design, frozen):
        (spec,) = [s for s in design["cases"] if s["instance"] == name]
        (public,) = load_public(args.cache, [name])
        task = public_instance(spec, public)
        entries = read_frozen(frozen)
        image_ids = {
            json.loads((frozen / e["report"]).read_bytes())["image"] for e in entries
        }
        (image,) = image_ids
        args.output.mkdir(parents=True, exist_ok=False)
        with prepare(
            args.cache, task, production_patch=public["patch"].encode()
        ) as case:
            report = measure(Sandbox(case, image), args.panel, frozen, entries)
    write_json(args.output / "panel-results.json", report)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
