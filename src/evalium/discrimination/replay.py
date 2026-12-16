"""Execute frozen tests against independent, calibrated panel variants."""

import ast
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ..case import Instance, prepare, sha
from ..developer_selectors import developer_panel, frozen_patch_paths
from ..generation.edit_identity import tree_id
from ..images import reported_image_pin
from ..sandbox import Sandbox
from ..study import VERIFIED_PARQUET_SHA256, compare_instance, read_frozen
from .outcomes import PANEL_REPEATS, witness_outcome, witness_relation
from .scoring import score_panel


def panel_file(directory, name, digest):
    if Path(name).name != name or (directory / name).is_symlink():
        raise ValueError(f"Expected a local panel filename: {name}")
    data = (directory / name).read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Panel artifact checksum mismatch: {name}")
    return data


def developer_profile(replay, patch, selectors, native, work):
    # The generated candidates were already executed on a clean variant.
    snapshot = Path(work) / "developer"
    shutil.copytree(replay.case.head, snapshot, symlinks=True)
    applied = subprocess.run(["git", "apply", "-"], cwd=snapshot, input=patch, capture_output=True, check=False)
    if applied.returncode:
        return {"status": "developer_patch_apply_failed"}
    selection = developer_panel(native, selectors, changed_files=frozen_patch_paths(snapshot, patch), root=snapshot)
    if selection is None:
        return {"status": "unsupported_developer_selectors"}
    worker = Sandbox(replace(replay.case, head=snapshot), replay.image, platform=replay.platform,
                     python=replay.python, native_panel=selection)
    worker.changed = {}
    observations = [worker.observe("head", b"", "panel") for _ in range(PANEL_REPEATS)]
    return {"status": "measured", "instance": replay.case.instance.instance_id,
            "image_id": replay.image, "developer_patch_sha256": sha(patch), "observations": observations}


def shared_feedback_edit(snapshot, edits):
    for path, digest in edits:
        file = (snapshot / path).resolve()
        if not file.is_relative_to(snapshot.resolve()):
            raise ValueError("Invalid feedback edit path")
        if not file.is_file():
            continue
        content = file.read_bytes()
        if digest.startswith("ast:"):
            try:
                if tree_id(path, content) == digest:
                    return True
            except (SyntaxError, ValueError, RecursionError):
                # An unreadable variant cannot demonstrate independence.
                return True
        elif sha(path.encode() + b"\0" + content) == digest:
            return True
    return False


def feedback_edit_keys(report, sandbox=None):
    """Recover AST identities from the pinned snapshots for older byte-only ledgers."""
    rivals = None
    edits = set()
    for evidence in ("review_conversion", "hardening", "behavioral_selection"):
        record = report.get(evidence, {})
        # Count even the discarded training edits when excluding held-out overlap.
        for edit in [*record.get("offered_edits", []), *record.get("qualification", {}).get("screened", [])]:
            edits.add((edit["path"], edit["id"]))
            if "tree_id" in edit:
                edits.add((edit["path"], edit["tree_id"]))
            elif sandbox is not None:
                from ..generation.review_probes import public_rivals

                if rivals is None:
                    rivals = public_rivals(sandbox)
                rival = rivals.get(edit["id"])
                if rival is None or rival.path != edit["path"]:
                    raise ValueError("Cannot verify the identity of a generation feedback edit")
                edits.add((rival.path, tree_id(rival.path, rival.content)))
    return edits


def calibration_order(panel, report):
    """Use only independent calibration outcomes to open replacement slots."""
    variants = panel["variants"]
    policy = panel.get("reserve_policy")
    if not policy:
        yield from variants
        return
    prefix = policy["primary_count"]
    target = policy["partial_target"]
    if (not 0 < prefix <= len(variants) or not 0 <= len(variants) - prefix <= policy["limit"]
            or target < 1 or policy["control_target"] < 1
            or any(v["role"] != "partial_fix" for v in variants[prefix:])):
        raise ValueError("Invalid reserve policy")
    report["reserve_policy"] = policy
    yield from variants[:prefix]
    for variant in variants[prefix:]:
        if sum(v["role"] == "partial_fix" and v["status"] == "calibrated"
               for v in report["variants"]) >= target:
            break
        yield variant
    report["unused_reserve_ids"] = [v["id"] for v in variants[len(report["variants"]):]]


def measure(sandbox, panel_path, frozen, entries, developer=None):
    from ..evaluation import final_score

    panel_bytes = panel_path.read_bytes()
    panel = json.loads(panel_bytes)
    task = sandbox.case.instance
    if (task.instance_id, task.base_commit, sha(sandbox.case.patch.encode())) != (
            panel["instance"], panel["base_commit"], panel["patch_sha256"]):
        raise ValueError("Panel targets a different production revision")
    witness = panel_file(panel_path.parent, panel["witness"], panel["witness_sha256"])
    if any(row["candidate_sha256"] == sha(witness) for row in entries):
        raise ValueError("Panel witness duplicates a frozen candidate")
    ids = [v["id"] for v in panel["variants"]]
    roles = {v["role"] for v in panel["variants"]}
    if len({v["sha256"] for v in panel["variants"]}) != len(ids):
        raise ValueError("Duplicate panel patches cannot count as independent variants")
    if len(set(ids)) != len(ids) or roles != {"accepted_control", "partial_fix"}:
        raise ValueError("Expected distinct variants with partial fixes and an accepted control")
    report = {"instance": task.instance_id, "base_commit": task.base_commit,
              "production_patch_sha256": panel["patch_sha256"], "panel_sha256": sha(panel_bytes),
              "image_id": sandbox.image, "variants": [], "candidates": []}
    report["witness_sha256"] = sha(witness)
    witness_trees = {ast.dump(ast.parse(witness))}
    confirmation = None
    if "confirmation" in panel or "confirmation_sha256" in panel:
        confirmation = panel_file(panel_path.parent, panel["confirmation"], panel["confirmation_sha256"])
        witness_trees.add(ast.dump(ast.parse(confirmation)))
        if len(witness_trees) != 2:
            raise ValueError("Confirmation must differ from the witness")
        report["confirmation_sha256"] = sha(confirmation)
    # Formatting or comments cannot turn a candidate into independent evidence.
    for entry in entries:
        source = (frozen / entry["candidate"]).read_bytes()
        if sha(source) != entry["candidate_sha256"]:
            raise ValueError("Frozen candidate changed")
        try:
            candidate_tree = ast.dump(ast.parse(source))
        except (ValueError, SyntaxError, RecursionError):
            continue
        if candidate_tree in witness_trees:
            raise ValueError("Witness duplicates a candidate")
    witness_reference = final_score(sandbox, witness)
    report["witness_reference"] = witness_reference
    if not witness_reference["behavioral_candidate"] or not witness_reference["p2p"]["passed"]:
        report["status"] = "reference_control_failed"
        return score_panel(report)
    if confirmation is not None:
        check = final_score(sandbox, confirmation)
        report["confirmation_reference"] = check
        if not check["behavioral_candidate"] or not check["p2p"]["passed"]:
            report["status"] = "reference_control_failed"
            return score_panel(report)
    candidates = []
    feedback_edits = set()
    for entry in entries:
        stored = json.loads((frozen / entry["report"]).read_bytes())
        if (stored.get("image_id") or stored.get("image")) != sandbox.image:
            raise ValueError("Replay must use the same immutable image as generation")
        if (stored["base_commit"] != task.base_commit or
                stored["patch_sha256"] != panel["patch_sha256"]):
            raise ValueError("Frozen report targets a different production revision")
        feedback_edits.update(feedback_edit_keys(stored, sandbox))
        source = (frozen / entry["candidate"]).read_bytes()
        if sha(source) != entry["candidate_sha256"]:
            raise ValueError("Frozen candidate changed")
        reference = final_score(sandbox, source)
        row = {**entry, "reference": reference, "variants": {}}
        report["candidates"].append(row)
        if reference["behavioral_candidate"] and reference["p2p"]["passed"]:
            candidates.append((source, row))
    selectors = []
    native = sandbox.native_panel or {"pytest": task.panel, "options": []}
    if developer is not None:
        comparison = compare_instance(frozen, entries, developer, sandbox, native)
        selectors = comparison.get("developer_relevant_tests", [])
        report["developer_reference"] = comparison
    for variant in calibration_order(panel, report):
        delta = panel_file(panel_path.parent, variant["patch"], variant["sha256"])
        result = {**variant}
        report["variants"].append(result)
        with tempfile.TemporaryDirectory(prefix="evalium-panel-") as work:
            snapshot = Path(work) / "variant"
            shutil.copytree(sandbox.case.head, snapshot, symlinks=True)
            applied = subprocess.run(["git", "apply", "-"], cwd=snapshot, input=delta,
                                     capture_output=True, check=False)
            if applied.returncode:
                result["status"] = "patch_apply_failed"
                continue
            if shared_feedback_edit(snapshot, feedback_edits):
                result["status"] = "overlaps_generation_feedback"
                continue
            replay = Sandbox(replace(sandbox.case, head=snapshot), sandbox.image,
                             platform=sandbox.platform, python=sandbox.python, native_panel=sandbox.native_panel)
            # Original head line coordinates do not describe a variant.
            replay.changed = {}
            panel_obs = replay.observe("head", b"", "panel")
            if panel_obs["status"] != "passed":
                result.update(status="calibration_failed", calibration_reason="preexisting_panel_failed",
                              preexisting_panel=panel_obs, witness=[], witness_outcome="not_run")
                continue
            witness_obs = [replay.observe("head", witness) for _ in range(PANEL_REPEATS)]
            result.update(preexisting_panel=panel_obs, witness=witness_obs)
            expected = "accepted" if variant["role"] == "accepted_control" else "rejected"
            witness_test = witness_reference["observations"][0].get("test")
            observed = witness_outcome(witness_obs, witness_test, witness_reference)
            result["witness_outcome"] = observed
            if confirmation is not None:
                # A narrow first witness must not prevent a broader second check.
                observations = [replay.observe("head", confirmation) for _ in range(PANEL_REPEATS)]
                confirmation_test = report["confirmation_reference"]["observations"][0]["test"]
                confirmed = witness_outcome(observations, confirmation_test, report["confirmation_reference"])
                result.update(confirmation=observations, confirmation_outcome=confirmed)
                agreement = witness_relation(observed, confirmed)
                result["witness_relation"] = agreement
                if agreement == "disputed":
                    # Keep the raw replay for diagnosis. Never count this as a kill.
                    result.update(status="disputed", calibration_reason="witness_disagreement")
                elif observed != expected or confirmed != expected:
                    result.update(status="calibration_failed", calibration_reason=(
                        "inconclusive_witness" if agreement == "inconclusive" else "contradicted_by_both"))
                    continue
                else:
                    result["status"] = "calibrated"
            elif observed != expected:
                result["status"] = "calibration_failed"
                if observed == "inconclusive":
                    result["calibration_reason"] = "witness_inconclusive"
                elif expected == "rejected":
                    result["calibration_reason"] = "partial_survived_witness"
                else:
                    result["calibration_reason"] = "control_rejected_by_witness"
                continue
            else:
                result["status"] = "calibrated"
            for source, row in candidates:
                obs = [replay.observe("head", source) for _ in range(PANEL_REPEATS)]
                kinds = Counter(
                    (o.get("status"), o.get("exception"), bool(o.get("in_test_body"))) for o in obs
                )
                row["variants"][variant["id"]] = {
                    "observations": obs,
                    "failure_summary": [
                        {"status": status, "exception": exception, "in_test_body": in_body, "count": count}
                        for (status, exception, in_body), count in sorted(kinds.items(), key=lambda item: str(item[0]))
                    ],
                }
            if selectors:
                result["developer"] = {**developer_profile(replay, developer["test_patch"].encode(), selectors, native, work),
                                       "variant_sha256": variant["sha256"]}
    return score_panel(report)


def replay_panel(args, evaluate=None, *, instance_id=None):
    evaluate = evaluate or measure
    panel_path = getattr(args, "panel", None)
    entries = read_frozen(args.frozen)
    if instance_id is None:
        instance_id = json.loads(panel_path.read_bytes())["instance"]
    matching = [r for r in entries if r["instance"] == instance_id]
    if not matching:
        raise ValueError(f"No frozen candidates for {instance_id}")
    if args.output.exists():
        raise FileExistsError(args.output)
    developer = None
    if args.developer_dataset is not None:
        if sha(args.developer_dataset.read_bytes()) != VERIFIED_PARQUET_SHA256:
            raise ValueError("Unexpected developer dataset checksum")
        import pyarrow.parquet as pq
        developer, = pq.read_table(args.developer_dataset, columns=["instance_id", "test_patch", "FAIL_TO_PASS"],
                                   filters=[("instance_id", "=", instance_id)]).to_pylist()
    if args.official:
        from ..environments.evidence import replay_options
        from ..verified import load_public, prepare_verified
        row, = load_public(args.cache, [instance_id])
        reports = [json.loads((args.frozen / entry["report"]).read_bytes()) for entry in matching]
        sources = {record.get("image_source", "published") for record in reports}
        if len(sources) != 1:
            raise ValueError("Compare candidates from the same immutable environment in a discrimination panel")
        source, = sources
        pinned = reported_image_pin(reports)
        with prepare_verified(args.cache, row, pinned=pinned, source=source) as (_, sandbox, options):
            from ..sandbox import replay_deadline

            replay_deadline(sandbox, reports)
            for option in replay_options(sandbox, options, reports):
                sandbox.native_panel = option
                if all(sandbox.observe(side, b"", "panel")["status"] == "passed" for side in ("base", "head")):
                    break
            else:
                raise ValueError("No passing preexisting official test panel")
            return evaluate(sandbox, panel_path, args.frozen, matching, developer)
    else:
        with prepare(args.cache, Instance.load(instance_id)) as case:
            return evaluate(Sandbox(case, args.image), panel_path, args.frozen, matching, developer)


def discriminate(args):
    report = replay_panel(args)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "discrimination.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "complete" else 1
