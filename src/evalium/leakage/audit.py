"""Build the audit report from provenance checks and marker findings."""

import json
from pathlib import Path

from .inventory import _inventory, _study_inventory
from .markers import _marker_matches, _scan_files, _tokens, _visible_strings


def audit_experiment(experiment_dir):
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
        tokens = _tokens(root, panels)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append(f"marker inventory: {type(exc).__name__}")
        tokens = {}
    hits = []
    scanned = 0
    for path in sorted({f for directory in scan_roots for f in _scan_files(directory)}):
        try:
            text = path.read_text()
        except (OSError, UnicodeError) as exc:
            errors.append(f"{path.relative_to(root)}: {type(exc).__name__}")
            continue
        scanned += 1
        strings = [(None, text)]
        if path.suffix == ".json":
            try:
                strings = list(_visible_strings(json.loads(text)))
            except ValueError:
                errors.append(f"{path.relative_to(root)}: malformed JSON")
        for token, kinds in tokens.items():
            for kind in sorted(kinds):
                if _marker_matches(token, kind, strings):
                    hits.append({"file": str(path.relative_to(root)), "kind": kind, "token": token[:100]})
                    break
    if not scanned:
        errors.append("no generator artifacts were read")
    return {"status": "findings" if hits else "insufficient_evidence" if errors else "clean",
            "scanned_files": scanned, "forbidden_tokens": len(tokens), "evidence_gaps": errors, "hits": hits}
