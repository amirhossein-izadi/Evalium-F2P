"""Replay a handwritten probe and two archived SymPy tests in a local development image."""

import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq

from evalium.case import COVERAGE_HASH, Case, sha
from evalium.generation.review_probes import (
    check_gap,
    observe_twice,
    public_rivals,
    variant_worker,
)
from evalium.sandbox import Sandbox

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--base-archive",
    required=True,
    type=Path,
    help="git archive --format=tar.gz of the pinned base commit",
)
parser.add_argument("--cache", required=True, type=Path)
parser.add_argument(
    "--case-dir",
    required=True,
    type=Path,
    help="Archived verified generation directory for #24661",
)
parser.add_argument("--image", default="evalium-judge:sympy39")
args = parser.parse_args()
cache, case_dir = args.cache, args.case_dir
draft = (case_dir / "draft/candidate-1.py").read_bytes()
revision = (case_dir / "guided/candidate-2.py").read_bytes()
screen = json.loads((case_dir / "draft/screening.json").read_bytes())[0]
assert sha(draft) == screen["sha256"]
instance = "sympy__sympy-24661"
(row,) = pq.read_table(
    cache / "verified.parquet",
    columns=["instance_id", "base_commit", "patch"],
    filters=[("instance_id", "=", instance)],
).to_pylist()
probe = b"""import unittest
from sympy import Eq
from sympy.parsing.sympy_parser import parse_expr

class TestEquality(unittest.TestCase):
    def test_keeps_equality_symbolic(self):
        expression = parse_expr('1 == 2', evaluate=False)
        self.assertIsInstance(expression, Eq)
        self.assertEqual(expression.args, (1, 2))
"""
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    base = root / "base"
    head = root / "head"
    lib = root / "coverage"
    with tarfile.open(args.base_archive) as t:
        assert t.pax_headers.get("comment") == row["base_commit"]
        t.extractall(base, filter="data")
    shutil.copytree(base, head, symlinks=True)
    subprocess.run(
        ["git", "apply", "-"], cwd=head, input=row["patch"].encode(), check=True
    )
    wheel = cache / "coverage-7.6.12.whl"
    assert sha(wheel.read_bytes()) == COVERAGE_HASH
    with zipfile.ZipFile(wheel) as z:
        z.extractall(lib)
    native = json.loads((case_dir / "result.json").read_bytes())["panel"]
    native["command"][0] = "python"
    box = Sandbox(
        Case(
            SimpleNamespace(instance_id=instance, panel=[]),
            base,
            head,
            lib,
            row["patch"],
        ),
        args.image,
        native_panel=native,
    )
    rivals = public_rivals(box)
    (rival,) = [r for r in rivals.values() if r.change == "omit mapping entry ast.Eq"]
    result = check_gap(box, rival, draft, screen["observations"][0]["test"], probe)
    summary = {
        "instance": instance,
        "base_commit": row["base_commit"],
        "patch_sha256": sha(row["patch"].encode()),
        "image_id": box.image,
        "environment": "local development image",
        "proposal_source": "handwritten diagnostic; no model call",
        "offered_edits": len(rivals),
        "edit": rival.describe(),
        "probe_source": probe.decode(),
        "status": result["status"],
        "reference": [
            (o["revision"], o["status"]) for o in result["reference"]["observations"]
        ],
        "preexisting": result.get("preexisting", {}).get("status"),
        "draft_sha256": sha(draft),
        "draft_variant": [o["status"] for o in result.get("draft", {}).get("runs", [])],
        "probe_variant": [o["status"] for o in result.get("probe", {}).get("runs", [])],
    }
    if result["status"] == "confirmed":
        screening = json.loads((case_dir / "guided/screening.json").read_bytes())[1]
        assert sha(revision) == screening["sha256"]
        ref = box.verify(revision, repeats=2)
        assert ref["behavioral_candidate"]
        with variant_worker(box, rival) as v:
            obs = observe_twice(v, revision, ref["observations"][0]["test"])
            summary.update(
                archived_revision_sha256=sha(revision),
                archived_revision_on_variant=obs["outcome"],
            )
    print(json.dumps(summary, indent=2))
    assert result["status"] == "confirmed"
