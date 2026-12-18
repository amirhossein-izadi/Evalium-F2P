"""Coordinate case and stage leakage audits."""
from hashlib import sha256

from .draft_audit import (
    _draft_context_errors, _draft_quality_errors, _matches_failure_repair, _recovered_fork_errors,
    _shared_repair_errors,
)
from .hardening_audit import _hardening_errors
from .previews import _preview_event_ids, _preview_events, _verify_previews
from .selection import verify_frozen_selections
from .stage_audit import _stage_errors, verify_adaptive, verify_recoveries, verify_selection_replays
from .traces import _json, _verify_public_history, _verify_trace


def _writer_prompts(manifest):
    """Compare the writer surface without injecting post-freeze judge assets into it."""
    prompts = manifest.get("prompts")
    if not manifest.get("semantic_judges"):
        return prompts
    writer = dict(prompts)
    if not writer.pop("review_protocol_sha256", None):
        raise ValueError("missing semantic review fingerprints")
    assets = dict(writer["asset_sha256"])
    for name in ("semantic_judge.md", "scenario_checklist.md"):
        if not assets.pop(name, None):
            raise ValueError("missing semantic review asset")
    return {**writer, "asset_sha256": assets}


def _verify_paired_focus(case):
    full, focused = (case / name for name in ("guided", "guided_focused"))
    a, b = (_json(path / "protocol.json") for path in (full, focused))
    history = _json(case / "draft" / "screening.json")
    if "draft_quality" in a.get("writer_interventions", []):
        digest = _json(case / "draft" / "draft-quality.json")["anchor_sha256"]
        anchor = next(({**row, "artifact": "candidate-1.py"} for row in history if row["sha256"] == digest), None)
        if anchor is None:
            raise ValueError("Missing selected draft")
    else:
        anchor = history[-1]
    if (not a.get("revision_prompt") or not b["revision_prompt"].endswith("\n" + a["revision_prompt"])
            or a.get("revision_context") is not None or b.get("revision_context") != "focused"
            or a["revision_conversation"] == b["revision_conversation"]
            or any(a[key] != b[key] for key in ("draft_conversation", "draft_sha256", "common_coverage_targets",
                                               "uncovered_changed_lines_shown", "uncovered_changed_branches_shown"))
            or a["draft_sha256"] != anchor["sha256"]
            or _json(full / "usage.json")["dispatch_limit"] != _json(focused / "usage.json")["dispatch_limit"]):
        raise ValueError("Mismatched paired refinement evidence")
    for path in (full, focused):
        trial = _json(path / "screening.json")[0]
        if trial != anchor or sha256((path / trial["artifact"]).read_bytes()).hexdigest() != anchor["sha256"]:
            raise ValueError("Mismatched paired refinement anchor")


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
    refinement = manifest.get("refinement_protocol", "legacy")
    prefer_revision = manifest["contrast"] != "off" or bool(manifest.get("judge")) or refinement != "legacy"
    for model in models:
        folder = root / "models" / model["label"]
        cohort = _json(folder / "cohort.json")
        from ..benchmark import generation_arms
        arms = generation_arms(contrast=manifest["contrast"] != "off", judge=manifest.get("judge", False),
                               refinement_protocol=refinement, writer_interventions=manifest.get("writer_interventions", ()))
        if (cohort["model"] != model["model"] or cohort["instances"] != instances
                or cohort["arms"] != arms
                or cohort.get("evidence_schema") != manifest.get("evidence_schema")
                or cohort.get("build_inputs_sha256") != manifest.get("build_inputs_sha256")
                or cohort.get("prompts") != _writer_prompts(manifest)
                or cohort.get("draft_access_context") != manifest.get("draft_access_context")
                or cohort.get("feedback_policy") != manifest.get("feedback_policy")
                or cohort.get("writer_interventions", []) != manifest.get("writer_interventions", [])):
            problems.append(f"{folder.name}: inconsistent cohort")
        for instance in instances:
            case = folder / instance
            result = _json(case / "result.json")
            statuses = {r["arm"]: r["status"] for r in result["runs"]}
            if (result["instance"] == instance and result.get("finished") is True
                    and result.get("status") == "error" and not statuses):
                problems.append(f"{instance}: stopped in {result.get('phase', 'unknown phase')} "
                                f"before recording arms ({result.get('error_type', 'unknown error')})")
                continue
            if result["instance"] != instance or not cohort["arms"] or len(statuses) != len(result["runs"]) or set(statuses) != set(cohort["arms"]):
                problems.append(f"{instance}: incomplete arm ledger")
            stages = ["draft", *(arm for arm in cohort["arms"] if statuses.get(arm) != "no_shared_draft")]
            if (manifest.get("draft_access_context") or (
                    manifest.get("protocol_revision", 0) >= 8
                    and manifest.get("refinement_protocol") == "historical" and manifest.get("base_examples", True))):
                problems.extend(_draft_context_errors(case, stages[1:],
                                                      expect_access=manifest.get("draft_access_context", False),
                                                      traced_setup="traced_setup" in manifest.get("writer_interventions", [])))
            interventions = manifest.get("writer_interventions", [])
            for arm in stages[1:]:
                protocol = _json(case / arm / "protocol.json")
                if (protocol.get("writer_interventions", []) != interventions
                        or (protocol.get("revision_context") == "focused") != (
                            ("focused_refinement" in interventions or arm == "guided_focused")
                            and protocol.get("adaptive_decision") not in {"all_detected", "no_rivals", "no_confirmed_gap"})):
                    problems.append(f"{case.name}/{arm}: inconsistent writer interventions")
                if manifest.get("feedback_policy") and protocol.get("feedback_policy") != manifest["feedback_policy"]:
                    problems.append(f"{case.name}/{arm}: inconsistent feedback policy")
            if "paired_focus" in interventions and len(stages) > 1:
                _verify_paired_focus(case)
            if "draft_quality" in interventions and len(stages) > 1:
                problems.extend(_draft_quality_errors(
                    case, stages[1:], cohort["review_protocol"]["draft_call_limit"],
                    failure_repair="failure_repair" in interventions,
                    iterative="iterative_repair" in interventions,
                    retain_trigger="retain_trigger" in interventions,
                    scoped_oracle="scoped_oracle" in interventions,
                    joint_repair="joint_repair" in interventions,
                    adaptive_joint_repair="adaptive_joint_repair" in interventions,
                    branch_repair="branch_repair" in interventions,
                    observable_repair="observable_repair" in interventions,
                    progress="progress_repair" in interventions,
                    teardown="restore_teardown" in interventions,
                    prerequisites="prerequisite_checks" in interventions,
                    setup_probe="setup_probe" in interventions,
                ))
            if manifest.get("refinement_protocol") == "repair_probe":
                problems.extend(_shared_repair_errors(case, stages[1:], cohort["review_protocol"]["draft_call_limit"]))
            if manifest.get("refinement_protocol") == "hardening":
                if "judge" in stages:
                    problems.extend(_hardening_errors(case / "judge"))
                if "hardening_control" in stages:
                    problems.extend(_hardening_errors(case / "hardening_control"))
            problems.extend(_stage_errors(
                root, case, stages, all(v == "no_shared_draft" for v in statuses.values()),
                refinement_protocol=refinement, expected_preference=prefer_revision,
                writer_flags=interventions,
            ))
    frozen = root / "frozen"
    if frozen.exists():
        from ..research.freeze import read_frozen

        try:
            verify_frozen_selections(root, read_frozen(frozen))
        except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            problems.append(f"frozen selection: {exc}")
    return problems


def _study_inventory(root, scan_roots, panels):
    from ..repository.case import Instance, available_cases
    from ..artifacts import sha

    design = _json(root / "design.json")
    results = _json(root / "results.json")
    if results["design_sha256"] != sha((root / "design.json").read_bytes()) or not design["cases"]:
        raise ValueError("missing or mismatched study design")
    problems = []
    configured_cases = set(available_cases())
    for spec in design["cases"]:
        case = root / spec["instance"]
        outcome = results["cases"][spec["instance"]]
        stages = ["draft", *design["arms"]]
        scan_roots.extend(case / stage for stage in stages)
        instance = Instance.load(case.name) if case.name in configured_cases else None
        problems.extend(_stage_errors(root, case, stages, no_draft=False, instance=instance,
                                      refinement_protocol=design.get("refinement_protocol"),
                                      writer_flags=design.get("writer_interventions", [])))
        panel_path = case / "panel-results.json"
        panels.append(panel_path)
        panel = _json(panel_path)
        if (panel["instance"] != spec["instance"] or panel["panel_sha256"] != spec["panel_sha256"]
                or not panel["variants"] or outcome["status"] != "complete"):
            problems.append(f"{case.name}: incomplete panel inventory")
    return problems
