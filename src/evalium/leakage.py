"""Audit visible artifacts for explicit evaluator-only markers."""
import json
import re
from pathlib import Path

from .developer_selectors import django_label


def _tokens(experiment_dir, study_panels=()):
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
                if not isinstance(selector, str):
                    continue
                native_label = django_label(selector)
                if "::" in selector or native_label:
                    add("developer_selector", selector)
                if native_label:
                    add("developer_selector", native_label)
            for source in (row.get("review_sources") or {}).values():
                for line in str(source).splitlines():
                    line = line.strip()
                    if len(line) >= 50:
                        add("developer_source_line", line[:100])

    panels = [*(experiment_dir / "panels").rglob("discrimination.json"), *study_panels]
    for path in panels:
        doc = _json(path)
        for variant in doc.get("variants", []):
            add("panel_variant_id", variant.get("id", ""))
            add("panel_patch", variant.get("patch", ""))

    manifest_path = experiment_dir / "experiment.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for panel in manifest.get("panels", []):
            add("panel_path", Path(panel).name)
    return tokens


def _scan_files(experiment_dir):
    patterns = ("trajectory/**/event-*.json", "trajectory/**/base_state.json",
                "screening.json", "candidate-*.py", "selected.py", "protocol.json", "behavior-review.json",
                "base-usage.json", "shared-repair.json", "hardening.json")
    files = []
    seen = set()
    for pattern in patterns:
        for path in sorted(experiment_dir.rglob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                files.append(path)
    return files


def _json(path):
    return json.loads(path.read_text())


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


def _verify_trace(stage, usage):
    turns = usage["sdk_turns"]
    if not turns:
        raise ValueError("missing SDK turn ledger")
    expected = {}
    for turn in turns:
        cid = turn["conversation_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", cid):
            raise ValueError("invalid conversation id")
        end = turn["start_event_index"] + turn["event_count"]
        expected[cid] = max(end, expected.get(cid, 0))
    for cid, end in expected.items():
        # SDK forks persist next to the shared draft.
        trace = stage.parent / "draft" / "trajectory" / cid
        state = _json(trace / "base_state.json")
        events = sorted((trace / "events").glob("event-*.json"))
        if (not end or len(events) != end or state["id"].replace("-", "") != cid
                or state["leaf_event_id"] != _json(events[-1])["id"]):
            raise ValueError("incomplete SDK trajectory")
        for index, event in enumerate(events):
            if event.name != f"event-{index:05}-{_json(event)['id']}.json":
                raise ValueError("missing or mismatched SDK event")


def _inventory(root):
    manifest = _json(root / "experiment.json")
    problems = []
    models, instances = manifest["models"], manifest["instances"]
    if not models or not instances:
        raise ValueError("empty experiment assignment")
    if manifest.get("compare_originals"):
        comparison = _json(root / "developer" / "comparison.json")
        if ({row["instance"] for row in comparison} != set(instances)
                or any(not isinstance(row.get("developer_tests"), list) for row in comparison)):
            problems.append("missing developer comparison")
    for instance in manifest["panel_hashes"]:
        panel = _json(root / "panels" / instance / "discrimination.json")
        if (panel["instance"] != instance or not panel["variants"]
                or panel["panel_sha256"] != manifest["panel_hashes"][instance]):
            problems.append(f"{instance}: missing panel markers")
    for model in models:
        folder = root / "models" / model["label"]
        cohort = _json(folder / "cohort.json")
        from .benchmark import generation_arms
        arms = generation_arms(contrast=manifest["contrast"] != "off", judge=manifest.get("judge", False),
                               refinement_protocol=manifest.get("refinement_protocol", "legacy"))
        if (cohort["model"] != model["model"] or cohort["instances"] != instances
                or set(cohort["arms"]) != set(arms)
                or cohort.get("draft_access_context") != manifest.get("draft_access_context")
                or cohort.get("feedback_policy") != manifest.get("feedback_policy")):
            problems.append(f"{folder.name}: inconsistent cohort")
        for instance in instances:
            case = folder / instance
            result = _json(case / "result.json")
            statuses = {r["arm"]: r["status"] for r in result["runs"]}
            if result["instance"] != instance or not cohort["arms"] or set(statuses) != set(cohort["arms"]):
                problems.append(f"{instance}: incomplete arm ledger")
            stages = ["draft", *(arm for arm in cohort["arms"] if statuses.get(arm) != "no_shared_draft")]
            if (manifest.get("draft_access_context") or (
                    manifest.get("protocol_revision", 0) >= 8
                    and manifest.get("refinement_protocol") == "historical" and manifest.get("base_examples", True))):
                problems.extend(_draft_context_errors(case, stages[1:],
                                                      expect_access=manifest.get("draft_access_context", False)))
            if manifest.get("feedback_policy"):
                for arm in stages[1:]:
                    if _json(case / arm / "protocol.json").get("feedback_policy") != manifest["feedback_policy"]:
                        problems.append(f"{case.name}/{arm}: inconsistent feedback policy")
            if manifest.get("refinement_protocol") == "repair_probe":
                problems.extend(_shared_repair_errors(case, stages[1:], cohort["review_protocol"]["draft_call_limit"]))
            if manifest.get("refinement_protocol") == "hardening" and "judge" in stages:
                problems.extend(_hardening_errors(case / "judge"))
            problems.extend(_stage_errors(root, case, stages, all(v == "no_shared_draft" for v in statuses.values())))
    return problems


def _hardening_errors(stage):
    from .case import sha
    from .discrimination.outcomes import outcome
    from .generation.hardening import promotion

    try:
        ledger = _json(stage / "hardening.json")
        screened = _json(stage / "screening.json")
        report = _json(stage / "report.json")
        rows = ledger["attempts"]
        if not rows or len(rows) != len(screened) or report["hardening"] != ledger:
            raise ValueError("incomplete hardening history")
        incumbent = rows[0]
        for index, (row, screen) in enumerate(zip(rows, screened, strict=True)):
            if (row["artifact"] != screen["artifact"] or row["sha256"] != screen["sha256"]
                    or sha((stage / row["artifact"]).read_bytes()) != row["sha256"]):
                raise ValueError("hardening candidate mismatch")
            test = screen["observations"][0].get("test")
            measured = {key: outcome(runs, test) for key, runs in row["observations"].items()
                        if ledger["controls"][key]["status"] == "passed" and len(runs) == 2}
            head = row["head_joint"] or {}
            eligible = bool(screen["behavioral_candidate"] and head.get("status") == "passed"
                            and head.get("panel", {}).get("status") == "passed")
            if row["outcomes"] != measured or row["reference_eligible"] != eligible:
                raise ValueError("hardening evidence mismatch")
            if index:
                decision = promotion(incumbent, row)
                if row["promotion"] != decision:
                    raise ValueError("hardening promotion mismatch")
                if decision["promoted"]:
                    incumbent = row
        if (ledger["selected"] != incumbent["artifact"] or ledger["selected_sha256"] != incumbent["sha256"]
                or sha((stage / "selected.py").read_bytes()) != incumbent["sha256"]):
            raise ValueError("hardening selection mismatch")
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        return [f"{stage.parent.name}/judge: invalid hardening evidence ({type(exc).__name__})"]
    return []


def _draft_context_errors(case, arms, *, expect_access=False):
    from .case import sha

    path = case / "draft" / "base-usage.json"
    try:
        raw = path.read_bytes()
        evidence = json.loads(raw)
        if evidence.get("revision") != "base" or evidence.get("status") not in {"found", "no_public_api", "no_cited_call"}:
            return [f"{case.name}: invalid base-test context"]
        access = evidence.get("access", {})
        kind = "dynamic_base_access" if expect_access == "dynamic" else "static_base_access"
        if expect_access and (access.get("kind") != kind
                              or access.get("mode") != (expect_access if isinstance(expect_access, str) else None)):
            return [f"{case.name}: missing or invalid base access context"]
        if expect_access == "dynamic" and not isinstance(access.get("trace", {}).get("routes"), list):
            return [f"{case.name}: missing dynamic access trace"]
        digest = sha(raw)
        return [f"{case.name}/{arm}: base-test context digest mismatch" for arm in arms
                if _json(case / arm / "protocol.json").get("draft_base_usage_sha256") != digest]
    except (OSError, ValueError, AttributeError):
        return [f"{case.name}: missing or unreadable base-test context evidence"]


def _shared_repair_errors(case, arms, dispatch_limit):
    """Bind the common anchor to the screened bytes in each registered fork."""
    from .case import sha

    stage = case / "draft"
    raw = (stage / "shared-repair.json").read_bytes()
    record = json.loads(raw)
    usage = _json(stage / "usage.json")
    before = record["draft_dispatches"]
    extra = record["repair_dispatches"]
    if (record["dispatch_limit"] != dispatch_limit or not 0 <= before < dispatch_limit
            or extra not in (0, 1) or before + extra != usage["dispatch_count"]):
        return [f"{case.name}: inconsistent shared dispatch accounting"]
    screened = _json(stage / "screening.json") if (stage / "screening.json").exists() else []
    attempts = [record["initial_sha256"], record["repair_sha256"]]
    if (record["repair_sha256"] and (not record["initial_sha256"] or not extra)
            or [h for h in attempts if h] != [r["sha256"] for r in screened]):
        return [f"{case.name}: shared screening history mismatch"]
    for row in screened:
        if sha((stage / row["artifact"]).read_bytes()) != row["sha256"]:
            return [f"{case.name}: shared candidate digest mismatch"]
    anchor = screened[-1]["sha256"] if screened else None
    if record["anchor_sha256"] != anchor or bool(arms) != bool(anchor):
        return [f"{case.name}: missing or inconsistent shared anchor"]
    for arm in arms:
        protocol = _json(case / arm / "protocol.json")
        fork = _json(case / arm / "screening.json")[0]
        if (protocol.get("shared_repair_sha256") != sha(raw) or protocol.get("draft_sha256") != anchor
                or fork["sha256"] != anchor or sha((case / arm / fork["artifact"]).read_bytes()) != anchor):
            return [f"{case.name}/{arm}: shared anchor digest mismatch"]
    return []


def _stage_errors(root, case, stages, no_draft):
    problems = []
    for name in stages:
        stage = case / name
        try:
            usage = _json(stage / "usage.json")
            _verify_trace(stage, usage)
            if name != "draft":
                protocol = _json(stage / "protocol.json")
                if (protocol["arm"] != name or
                        usage["sdk_turns"][-1]["conversation_id"] != protocol["revision_conversation"]):
                    raise ValueError("arm and conversation disagree")
                (stage / "selected.py").stat()
                if name in {"judge", "review"}:
                    _json(stage / "behavior-review.json")
            if name != "draft" or not no_draft:
                entries = _json(stage / "screening.json")
                if not entries:
                    raise ValueError("missing screening observations")
                for row in entries:
                    (stage / row["artifact"]).stat()
        except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            problems.append(f"{stage.relative_to(root)}: {type(exc).__name__}")
    return problems


def _study_inventory(root, scan_roots, panels):
    from .case import sha

    design = _json(root / "design.json")
    results = _json(root / "results.json")
    if results["design_sha256"] != sha((root / "design.json").read_bytes()) or not design["cases"]:
        raise ValueError("missing or mismatched study design")
    problems = []
    for spec in design["cases"]:
        case = root / spec["instance"]
        outcome = results["cases"][spec["instance"]]
        stages = ["draft", *design["arms"]]
        scan_roots.extend(case / stage for stage in stages)
        problems.extend(_stage_errors(root, case, stages, no_draft=False))
        panel_path = case / "panel-results.json"
        panels.append(panel_path)
        panel = _json(panel_path)
        if (panel["instance"] != spec["instance"] or panel["panel_sha256"] != spec["panel_sha256"]
                or not panel["variants"] or outcome["status"] != "complete"):
            problems.append(f"{case.name}: incomplete panel inventory")
    return problems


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
