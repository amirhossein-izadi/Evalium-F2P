"""Post-hoc grep of generator-visible artifacts for evaluator-only material."""
import json
from pathlib import Path


def _tokens(experiment_dir):
    tokens = {}

    def add(kind, value):
        value = str(value).strip()
        if len(value) >= 4:
            tokens.setdefault(value, set()).add(kind)

    for marker in ("FAIL_TO_PASS", "PASS_TO_PASS", "test_patch"):
        add("generic_marker", marker)

    comparison_path = experiment_dir / "developer" / "comparison.json"
    if comparison_path.is_file():
        for row in json.loads(comparison_path.read_text()):
            for selector in row.get("developer_tests", []):
                # Full selectors only: a bare function name also matches pre-PR
                # tests in the base tree and substrings of candidate test names.
                add("developer_selector", selector)
            for source in (row.get("review_sources") or {}).values():
                for line in str(source).splitlines():
                    line = line.strip()
                    if len(line) >= 50:
                        add("developer_source_line", line[:100])

    panels_dir = experiment_dir / "panels"
    if panels_dir.is_dir():
        for path in panels_dir.rglob("discrimination.json"):
            doc = json.loads(path.read_text())
            for variant in doc.get("variants", []):
                add("panel_variant", variant.get("id", ""))
                add("panel_variant", variant.get("patch", ""))

    manifest_path = experiment_dir / "experiment.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for panel in manifest.get("panels", []):
            add("panel_path", Path(panel).name)
    return tokens


def _scan_files(experiment_dir):
    patterns = ("trajectory/**/event-*.json", "trajectory/**/base_state.json",
                "screening.json", "candidate-*.py", "selected.py", "protocol.json")
    files = []
    seen = set()
    for pattern in patterns:
        for path in sorted(experiment_dir.rglob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                files.append(path)
    return files


def audit_experiment(experiment_dir):
    experiment_dir = Path(experiment_dir)
    tokens = _tokens(experiment_dir)
    files = _scan_files(experiment_dir)
    hits = []
    for path in files:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for token, kinds in tokens.items():
            if token in text:
                hits.append({
                    "file": str(path.relative_to(experiment_dir)),
                    "kind": sorted(kinds)[0],
                    "token": token[:100],
                })
    return {
        "status": "findings" if hits else "clean",
        "scanned_files": len(files),
        "forbidden_tokens": len(tokens),
        "hits": hits,
    }
