"""Collect evaluator markers and match them against generator-visible artifacts."""

import json
import re
from pathlib import Path

from ..developer_selectors import django_label


def _tokens(experiment_dir, study_panels=(), extra=(), *, instance=None, comparisons=None):
    tokens = {}
    developer_lines = {}

    def add(kind, value):
        value = str(value).strip()
        if len(value) >= 4:
            tokens.setdefault(value, set()).add(kind)

    for marker in ("FAIL_TO_PASS", "PASS_TO_PASS", "test_patch"):
        add("generic_marker", marker)

    comparison_path = experiment_dir / "developer" / "comparison.json"
    if comparisons is None:
        comparisons = json.loads(comparison_path.read_text()) if comparison_path.is_file() else []
    for group, include_names in ((comparisons, False), (extra, True)):
        for row in group:
            if instance is not None and row.get("instance") != instance:
                continue
            selectors = row.get("developer_tests", [])
            if not isinstance(selectors, list) or not all(isinstance(s, str) and s.strip() for s in selectors):
                raise ValueError("Invalid developer selectors")
            for selector in selectors:
                native_label = django_label(selector)
                if include_names or "::" in selector or native_label:
                    add("developer_selector", selector)
                if native_label:
                    add("developer_selector", native_label)
            for source in (row.get("review_sources") or {}).values():
                if source is None:  # A developer selector can lack an extractable method.
                    continue
                if not isinstance(source, str):
                    raise ValueError("Invalid developer source")
                for line in source.splitlines():
                    line = line.strip()
                    if len(line) >= 50:
                        add("developer_source_line", line[:100])
                        developer_lines.setdefault(line[:100], set()).add(line)

    panels = [*(experiment_dir / "panels").rglob("discrimination.json"), *study_panels]
    for path in panels:
        doc = json.loads(path.read_text())
        if instance is not None and doc.get("instance", path.parent.name) != instance:
            continue
        for variant in doc.get("variants", []):
            add("panel_variant_id", variant.get("id", ""))
            add("panel_patch", variant.get("patch", ""))

    manifest_path = experiment_dir / "experiment.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for panel in manifest.get("panels", []):
            add("panel_path", Path(panel).name)
    return tokens, developer_lines


def _scan_files(experiment_dir):
    patterns = ("trajectory/**/event-*.json", "trajectory/**/base_state.json",
                "screening.json", "candidate-*.py", "repair-*.py", "selected.py", "protocol.json", "behavior-review.json",
                "handoff.json", "base-usage.json", "draft-quality.json", "shared-repair.json", "hardening.json", "previews.json")
    files = []
    seen = set()
    for pattern in patterns:
        for path in sorted(experiment_dir.rglob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                files.append(path)
    return files


_VARIANT_FIELDS = {"variant", "variant_id", "panel_variant", "held_out_variant"}


def _visible_strings(value, field=None):
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield None, key
            yield from _visible_strings(child, key)
    elif isinstance(value, list):
        for child in value:
            yield from _visible_strings(child, field)


def _marker_matches(token, kind, strings):
    literal = re.escape(token)
    if kind == "panel_variant_id":
        names = "|".join(sorted(_VARIANT_FIELDS))
        tagged = re.compile(rf"(?<![\w-])(?:{names})[\"']?\s*[:=]\s*[\"']?{literal}(?![\w.-])")
        return any((field in _VARIANT_FIELDS and text == token) or tagged.search(text) for field, text in strings)
    if kind == "developer_source_line":
        return any(token in text for _, text in strings)
    # Match complete identifiers and allow selectors followed by a call or
    # a pytest parameter, without matching the prefix of another selector.
    marker = re.compile(rf"(?<![\w.-]){literal}(?![\w.-]|::)")
    return any(marker.search(text) for _, text in strings)
