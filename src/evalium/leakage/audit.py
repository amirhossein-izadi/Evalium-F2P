"""Build the audit report from provenance checks and marker findings."""

import json
from collections import defaultdict
from pathlib import Path

from .derivations import review_hints
from .inventory import _inventory, _study_inventory
from .lineage import SourceLineage
from .markers import _marker_matches, _scan_files, _visible_strings
from .scope import MarkerScope, marker_scope


def audit_experiment(experiment_dir, cache=None, *, developer_dataset=None):
    root = Path(experiment_dir)
    errors = []
    scan_roots, panels = [], []
    study = (root / "design.json").is_file() and not (root / "experiment.json").exists()
    comparison = (root / "comparison-manifest.json").is_file()
    try:
        if comparison:
            from .comparison import verify_comparison

            if study or (root / "experiment.json").exists():
                raise ValueError("Ambiguous experiment layout")
            verify_comparison(root, scan_roots)
        elif study:
            errors.extend(_study_inventory(root, scan_roots, panels))
        else:
            scan_roots.append(root / "models")
            errors.extend(_inventory(root))
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        errors.append(f"evidence inventory: {type(exc).__name__}")
    extra = []
    if developer_dataset is not None:
        from .developer_markers import sealed_markers

        try:
            extra = sealed_markers(root, developer_dataset, allow_subset=True)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, ImportError) as exc:
            errors.append(f"sealed marker inventory: {type(exc).__name__}")
    try:
        scope = marker_scope(root, panels, extra, sealed_required=developer_dataset is not None,
                             study=study, errors=errors)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ImportError) as exc:
        errors.append(f"marker inventory: {type(exc).__name__}")
        scope = MarkerScope(set(), True, False, set(), {None: ({}, {})})
    hits = []
    public_hits = []
    lineage = defaultdict(SourceLineage)
    scanned = 0
    for path in sorted({f for directory in scan_roots for f in _scan_files(directory)}):
        try:
            text = path.read_text()
        except (OSError, UnicodeError) as exc:
            errors.append(f"{path.relative_to(root)}: {type(exc).__name__}")
            continue
        scanned += 1
        relative_path = path.relative_to(root)
        parts = relative_path.parts
        case = root.joinpath(*parts[:3]) if len(parts) > 3 and parts[0] == "models" else None
        if comparison:
            instance = next(iter(scope.assigned), None)
        elif study:
            instance = parts[0]
        else:
            instance = case.name if case else None
        if instance not in scope.assigned:
            errors.append(f"{relative_path}: unassigned generator evidence")
            instance = None
        tokens, developer_lines = scope.markers[instance]
        valid = True
        strings = [(None, text)]
        if path.suffix == ".json":
            try:
                document = json.loads(text)
                strings = list(_visible_strings(document))
                if cache is not None and case is not None and isinstance(document, dict):
                    lineage[case].record(path, document, developer_lines)
            except (ValueError, KeyError, TypeError, AttributeError, IndexError):
                valid = False
                errors.append(f"{relative_path}: malformed JSON evidence")
        if valid:
            scope.scanned[instance] += 1
        for token, kinds in tokens.items():
            for kind in sorted(kinds):
                if _marker_matches(token, kind, strings):
                    hits.append((case, {"file": relative_path.as_posix(), "kind": kind,
                                        "instance": instance, "token": token[:100]}))
    if not scanned:
        errors.append("no generator artifacts were read")
    findings = []
    for case, hit in hits:
        if hit["kind"] == "developer_source_line" and case in lineage and hit["instance"]:
            full_lines = scope.markers[hit["instance"]][1][hit["token"]]
            sources = lineage[case].explain(case, Path(cache), root / hit["file"], full_lines)
            if sources:
                public_hits.append({**hit, "sources": sources})
                continue
        findings.append(hit)
    coverage = scope.summarize(findings, errors)
    tokens, _ = scope.markers[None]
    kinds = {kind for names in tokens.values() for kind in names}
    return {"status": "findings" if findings else "insufficient_evidence" if errors else "clean",
            "marker_scope": sorted(kinds),
            **({"sealed_developer_marker_instances": [row["instance"] for row in extra]}
               if developer_dataset is not None else {}),
            "developer_scope": coverage,
            "developer_markers_checked": bool(coverage) and all(
                row["status"] in {"checked", "findings"} for row in coverage.values()),
            "scanned_files": scanned, "forbidden_tokens": len(tokens), "evidence_gaps": errors,
            "hits": findings, "public_source_matches": public_hits,
            "review_hints": review_hints(root, cache, findings)}
