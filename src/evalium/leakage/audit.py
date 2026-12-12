"""Build the audit report from provenance checks and marker findings."""

import json
from collections import defaultdict
from pathlib import Path

from .derivations import review_hints
from .inventory import _inventory, _study_inventory
from .markers import _marker_matches, _scan_files, _tokens, _visible_strings
from .public_evidence import _displayed_source, corroborated_lines


def audit_experiment(experiment_dir, cache=None, *, developer_dataset=None):
    root = Path(experiment_dir)
    errors = []
    scan_roots, panels = [], []
    try:
        if (root / "design.json").is_file() and not (root / "experiment.json").exists():
            errors.extend(_study_inventory(root, scan_roots, panels))
        else:
            scan_roots.append(root / "models")
            errors.extend(_inventory(root))
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        errors.append(f"evidence inventory: {type(exc).__name__}")
    try:
        extra = []
        if developer_dataset is not None:
            from .developer_markers import sealed_markers

            extra = sealed_markers(root, developer_dataset)
        tokens, developer_lines = _tokens(root, panels, extra)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ImportError) as exc:
        errors.append(f"marker inventory: {type(exc).__name__}")
        tokens, developer_lines = {}, {}
    hits = []
    public_hits = []
    displayed = defaultdict(lambda: defaultdict(set))
    read_actions = {}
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
        strings = [(None, text)]
        if path.suffix == ".json":
            try:
                document = json.loads(text)
                strings = list(_visible_strings(document))
                if cache is not None and case is not None and isinstance(document, dict):
                    read_action = None
                    if path.name.startswith("event-") and path.parent.name == "events" and document.get("tool_name") == "read_source":
                        if document.get("kind") == "ActionEvent" and isinstance(document.get("id"), str):
                            read_actions[path.parent, document["id"]] = document
                        if document.get("kind") == "ObservationEvent" and isinstance(document.get("action_id"), str):
                            read_action = read_actions.pop((path.parent, document["action_id"]), None)
                    for source, lines in _displayed_source(document, read_action):
                        displayed[case][source].update(line.strip() for line in lines
                                                       if isinstance(line, str) and line.strip()[:100] in developer_lines)
            except ValueError:
                errors.append(f"{path.relative_to(root)}: malformed JSON")
        for token, kinds in tokens.items():
            for kind in sorted(kinds):
                if _marker_matches(token, kind, strings):
                    hits.append((case, {"file": relative_path.as_posix(), "kind": kind, "token": token[:100]}))
    if not scanned:
        errors.append("no generator artifacts were read")
    proofs = {}
    findings = []
    for case, hit in hits:
        if hit["kind"] == "developer_source_line" and case in displayed:
            full_lines = developer_lines[hit["token"]]
            if case not in proofs:
                proofs[case] = corroborated_lines(case, Path(cache), displayed[case])
            if full_lines <= proofs[case].keys():
                public_hits.append({**hit, "sources": [proofs[case][line] for line in sorted(full_lines)]})
                continue
        findings.append(hit)
    kinds = {kind for names in tokens.values() for kind in names}
    return {"status": "findings" if findings else "insufficient_evidence" if errors else "clean",
            "marker_scope": sorted(kinds),
            **({"sealed_developer_marker_instances": [row["instance"] for row in extra]}
               if developer_dataset is not None else {}),
            "developer_markers_checked": any(kind.startswith("developer_") for kind in kinds),
            "scanned_files": scanned, "forbidden_tokens": len(tokens), "evidence_gaps": errors,
            "hits": findings, "public_source_matches": public_hits,
            "review_hints": review_hints(root, cache, findings)}
