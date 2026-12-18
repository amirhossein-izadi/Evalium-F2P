"""Keep hidden marker coverage separate from generator trace completeness."""

import json
from collections import Counter
from dataclasses import dataclass, field

from .markers import _tokens


@dataclass
class MarkerScope:
    assigned: set[str]
    required: bool
    sealed_required: bool
    sealed: set[str]
    markers: dict = field(default_factory=dict)
    scanned: Counter = field(default_factory=Counter)

    def summarize(self, findings, errors):
        flagged = Counter(row.get("instance") for row in findings if row["kind"].startswith("developer_"))
        report = {}
        for instance in sorted(self.assigned):
            tokens, _ = self.markers[instance]
            count = sum(any(k.startswith("developer_") for k in kinds) for kinds in tokens.values())
            checked = bool(count and self.scanned[instance] and
                           (not self.sealed_required or instance in self.sealed))
            if not checked and (self.required or count):
                errors.append(f"{instance}: insufficient developer marker coverage")
                status = "insufficient_evidence"
            elif not checked:
                status = "not_applicable"
            else:
                status = "findings" if flagged[instance] else "checked"
            report[instance] = {"status": status, "markers": count, "scanned_files": self.scanned[instance],
                                "sealed": instance in self.sealed, "findings": flagged[instance]}
        return report


def marker_scope(root, panels, extra, *, sealed_required, study, errors):
    comparison = root / "developer/comparison.json"
    rows = json.loads(comparison.read_bytes()) if comparison.is_file() else []
    if not isinstance(rows, list):
        raise ValueError("Expected developer comparison rows")
    ids = [row.get("instance") for row in rows]
    if study:
        assigned = {row["instance"] for row in json.loads((root / "design.json").read_bytes())["cases"]}
        required = False
    elif (root / "comparison-manifest.json").is_file() and not (root / "experiment.json").exists():
        assigned = {json.loads((root / "comparison-manifest.json").read_bytes())["instance"]}
        required = True
    elif (root / "experiment.json").is_file():
        manifest = json.loads((root / "experiment.json").read_bytes())
        assigned = set(manifest["instances"])
        required = manifest.get("compare_originals") is not False
        if len(assigned) != len(manifest["instances"]):
            errors.append("duplicate experiment assignment")
    else:
        assigned = {p.name for p in (root / "models").glob("*/*") if p.is_dir()}
        required = True
    if not assigned or not all(isinstance(pr, str) and pr for pr in assigned):
        errors.append("missing or malformed assignment")
    if len(set(ids)) != len(ids) or not set(ids) <= assigned:
        errors.append("duplicate or unassigned developer comparison")
    result = MarkerScope(assigned, required or sealed_required or bool(rows), sealed_required,
                         {row["instance"] for row in extra})
    # The combined index only scans unassigned artifacts, which always produce a gap.
    for pr in [None, *sorted(assigned)]:
        result.markers[pr] = _tokens(root, panels, extra, instance=pr, comparisons=rows)
    return result
