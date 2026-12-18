"""Load hidden markers after freeze without executing or emulating the developer suite."""

import json

from ..cache import digest
from ..artifacts import sha
from ..research.freeze import read_frozen
from ..research.study import VERIFIED_PARQUET_SHA256


def sealed_markers(root, dataset, *, allow_subset=False):
    manifest = json.loads((root / "experiment.json").read_bytes())
    frozen = root / "frozen"
    entries = read_frozen(frozen)
    assigned = set(manifest["instances"])
    sealed = {e["instance"] for e in entries}
    if not sealed or not sealed <= assigned or (not allow_subset and sealed != assigned):
        raise ValueError("A sealed candidate per PR is required for the independent marker scan")
    assigned = sealed
    if digest(dataset) != VERIFIED_PARQUET_SHA256:
        raise ValueError("Developer dataset digest mismatch")

    import pyarrow.parquet as pq

    rows = pq.read_table(dataset, columns=["instance_id", "base_commit", "patch", "test_patch", "FAIL_TO_PASS"],
                         filters=[("instance_id", "in", sorted(assigned))]).to_pylist()
    indexed = {r["instance_id"]: r for r in rows}
    if set(indexed) != assigned or len(rows) != len(assigned):
        raise ValueError("Expected one dataset entry per PR")
    for entry in entries:
        report = json.loads((frozen / entry["report"]).read_bytes())
        row = indexed[entry["instance"]]
        if report["base_commit"] != row["base_commit"] or report["patch_sha256"] != sha(row["patch"].encode()):
            raise ValueError("Frozen candidate and developer markers refer to different revisions")
    markers = []
    for pr in sorted(assigned):
        row = indexed[pr]
        selectors = json.loads(row["FAIL_TO_PASS"])
        if not isinstance(selectors, list) or not all(isinstance(s, str) and s.strip() for s in selectors):
            raise ValueError("Invalid developer selectors")
        additions = [line[1:] for line in row["test_patch"].splitlines()
                     if line.startswith("+") and not line.startswith("+++ ")]
        if not any(len(line.strip()) >= 50 for line in additions) and not any(len(s.strip()) >= 4 for s in selectors):
            raise ValueError("No developer markers for one of the assigned PRs")
        markers.append({"instance": pr, "developer_tests": selectors, "review_sources": {"added": "\n".join(additions)}})
    return markers
