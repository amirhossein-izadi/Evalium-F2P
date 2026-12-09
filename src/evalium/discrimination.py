"""Evaluate frozen regression tests against an independent, calibrated panel."""
from collections import Counter
from dataclasses import replace
import json
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

from .case import Instance, prepare, sha
from .developer_selectors import selector_observations
from .sandbox import Sandbox, failure_signature
from .study import VERIFIED_PARQUET_SHA256, compare_instance, read_frozen

PANEL_REPEATS = 3


def outcome(observations, expected_test):
    """Only repeatable failures inside the assertion-bearing test count here."""
    if len(observations) < 2 or not expected_test or any(r.get("test") != expected_test for r in observations):
        return "inconclusive"
    if all(r["status"] == "passed" for r in observations):
        return "accepted"
    signatures = set()
    for r in observations:
        if (r["status"] != "assertion_failure" or r.get("exception") != "AssertionError"
                or not r.get("in_test_body")):
            return "inconclusive"
        signature = failure_signature(r)
        if not signature[-1]:
            return "inconclusive"
        signatures.add(signature)
    return "rejected" if len(signatures) == 1 else "inconclusive"


# An uncaught error can violate the same public contract as a witness that
# catches it and then asserts. Match the causal exception, not the wrapper.
_PRODUCT_FRAME = re.compile(r'^  File "/(?:repo|testbed)/([^"]+)", line (\d+), in (.+)$', re.M)
_PRODUCT_ERRORS = {"TypeError", "ValueError", "UnicodeDecodeError", "IndexError", "KeyError", "AttributeError"}


def product_exception_signature(observation, *, wrapped=False):
    if not observation.get("in_test_body"):
        return None
    trace = observation.get("detail", "")
    if wrapped:
        if observation.get("exception") != "AssertionError":
            return None
        sections = trace.split("During handling of the above exception, another exception occurred:")
        if len(sections) != 2:
            return None
        trace = sections[0]
    elif observation.get("status") != "error":
        return None
    lines = trace.strip().splitlines()
    frames = _PRODUCT_FRAME.findall(trace)
    kind = lines[-1].partition(":")[0] if lines else ""
    if kind not in _PRODUCT_ERRORS or not frames or (not wrapped and kind != observation.get("exception")):
        return None
    path, line, function = frames[-1]
    if not wrapped:
        product = observation.get("production_frames") or []
        if not product or product[-1] != {"path": path, "line": int(line), "function": function}:
            return None
    return kind, (path, line, function)


def variant_outcome(observations, expected_test, witness):
    strict = outcome(observations, expected_test)
    if strict != "inconclusive" or len(observations) < 2 or len(witness) < 2 or not expected_test:
        return strict
    if any(o.get("test") != expected_test for o in observations):
        return strict
    signatures = {product_exception_signature(o) for o in observations}
    reference = {product_exception_signature(o, wrapped=True) for o in witness}
    if len(signatures) == 1 and None not in signatures and signatures == reference:
        return "rejected"
    return strict


def panel_file(directory, name, digest):
    if Path(name).name != name:
        raise ValueError(f"Expected a local panel filename: {name}")
    data = (directory / name).read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Panel artifact checksum mismatch: {name}")
    return data


def developer_profile(replay, patch, selectors, native, work):
    # The generated candidates were already executed on a clean variant.
    snapshot = Path(work) / "developer"
    shutil.copytree(replay.case.head, snapshot, symlinks=True)
    applied = subprocess.run(["git", "apply", "-"], cwd=snapshot, input=patch, capture_output=True)
    if applied.returncode:
        return {"status": "developer_patch_apply_failed"}
    from .developer_selectors import developer_panel, frozen_patch_paths
    selection = developer_panel(native, selectors, changed_files=frozen_patch_paths(snapshot, patch))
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
        if file.is_file() and sha(path.encode() + b"\0" + file.read_bytes()) == digest:
            return True
    return False


def measure(sandbox, panel_path, frozen, entries, developer=None):
    from .evaluation import final_score

    panel_bytes = panel_path.read_bytes()
    panel = json.loads(panel_bytes)
    task = sandbox.case.instance
    if (task.instance_id, task.base_commit, sha(sandbox.case.patch.encode())) != (
            panel["instance"], panel["base_commit"], panel["patch_sha256"]):
        raise ValueError("Panel targets a different production revision")
    witness = panel_file(panel_path.parent, panel["witness"], panel["witness_sha256"])
    ids = [v["id"] for v in panel["variants"]]
    roles = {v["role"] for v in panel["variants"]}
    if len(set(ids)) != len(ids) or roles != {"accepted_control", "partial_fix"}:
        raise ValueError("Expected distinct variants with partial fixes and an accepted control")
    report = {"instance": task.instance_id, "base_commit": task.base_commit,
              "production_patch_sha256": panel["patch_sha256"], "panel_sha256": sha(panel_bytes),
              "image_id": sandbox.image, "variants": [], "candidates": []}
    witness_reference = final_score(sandbox, witness)
    report["witness_reference"] = witness_reference
    if not witness_reference["behavioral_candidate"] or not witness_reference["p2p"]["passed"]:
        report["status"] = "reference_control_failed"
        return report
    candidates = []
    feedback_edits = set()
    for entry in entries:
        stored = json.loads((frozen / entry["report"]).read_bytes())
        if (stored.get("image_id") or stored.get("image")) != sandbox.image:
            raise ValueError("Replay must use the same immutable image as generation")
        if (stored["base_commit"] != task.base_commit or
                stored["patch_sha256"] != panel["patch_sha256"]):
            raise ValueError("Frozen report targets a different production revision")
        for edit in stored.get("review_conversion", {}).get("offered_edits", []):
            feedback_edits.add((edit["path"], edit["id"]))
        source = (frozen / entry["candidate"]).read_bytes()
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
    for variant in panel["variants"]:
        delta = panel_file(panel_path.parent, variant["patch"], variant["sha256"])
        result = {**variant}
        report["variants"].append(result)
        with tempfile.TemporaryDirectory(prefix="evalium-panel-") as work:
            snapshot = Path(work) / "variant"
            shutil.copytree(sandbox.case.head, snapshot, symlinks=True)
            applied = subprocess.run(["git", "apply", "-"], cwd=snapshot, input=delta,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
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
            witness_obs = [replay.observe("head", witness) for _ in range(PANEL_REPEATS)]
            result.update(preexisting_panel=panel_obs, witness=witness_obs)
            expected = "accepted" if variant["role"] == "accepted_control" else "rejected"
            witness_test = witness_reference["observations"][0].get("test")
            if panel_obs["status"] != "passed" or outcome(witness_obs, witness_test) != expected:
                result["status"] = "calibration_failed"
                continue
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


def panel_metrics(variants, records, reference_eligible):
    """Finite-panel identification bounds include all planned variants in each denominator."""
    counts = {}
    bounds = {}
    for role, success in (("partial_fix", "rejected"), ("accepted_control", "accepted")):
        values = Counter()
        for name, variant in variants.items():
            if variant["role"] == role:
                record = records.get(name, {})
                value = record.get("outcome", "unmeasured") if variant.get("status") == "calibrated" else "unmeasured"
                values[value] += 1
        counts[role] = {k: values[k] for k in ("accepted", "rejected", "inconclusive", "unmeasured")}
        total = sum(values.values())
        lower = values[success]
        bounds[role] = {"minimum": lower, "maximum": lower + values["unmeasured"] + values["inconclusive"],
                        "total": total}
    controls = counts["accepted_control"]
    accepts = False if controls["rejected"] else None
    if controls["accepted"] == bounds["accepted_control"]["total"]:
        accepts = True
    faulty = bounds["partial_fix"]
    score = None
    if reference_eligible and accepts and faulty["minimum"] == faulty["maximum"]:
        score = {"rejected": faulty["minimum"], "total": faulty["total"]}
    return {"reference_eligible": reference_eligible, "accepts_controls": accepts,
            "partial_fix_outcomes": counts["partial_fix"], "control_outcomes": controls,
            "identification_bounds": bounds, "partial_fix_score": score}


def grade_variant(record, test, variant):
    observations = record.get("observations", [])
    if variant.get("status") != "calibrated" or len(observations) != PANEL_REPEATS:
        record.update(assertion_only_outcome="unmeasured", outcome="unmeasured")
        return
    record["assertion_only_outcome"] = outcome(observations, test)
    record["outcome"] = variant_outcome(observations, test, variant.get("witness", []))


def score_panel(report):
    """Regrade both origins from raw observations. Never promote missing evidence to a kill."""
    report["scoring_protocol"] = "shared-origin-witness-v3"
    if report.get("status") == "reference_control_failed":
        return report
    variants = {v["id"]: v for v in report["variants"]}
    if not variants or len(variants) != len(report["variants"]):
        raise ValueError("Missing or duplicate panel variant")
    if {v["role"] for v in variants.values()} != {"accepted_control", "partial_fix"}:
        raise ValueError("Panel must include a partial fix and a correct control")
    witness = report.get("witness_reference", {})
    reference_obs = witness.get("observations", [])
    witness_id = reference_obs[0].get("test") if reference_obs else None
    for variant in variants.values():
        if variant.get("status") != "calibrated":
            continue
        expected = "rejected" if variant["role"] == "partial_fix" else "accepted"
        evidence = variant.get("witness", [])
        if (not witness.get("behavioral_candidate") or not witness.get("p2p", {}).get("passed")
                or variant.get("preexisting_panel", {}).get("status") != "passed"
                or len(evidence) != PANEL_REPEATS or outcome(evidence, witness_id) != expected):
            variant["status"] = "calibration_evidence_failed"
    for row in report["candidates"]:
        if row["instance"] != report["instance"]:
            raise ValueError("Candidate and calibration target different instances")
        reference = row["reference"]
        observations = reference["observations"]
        test = observations[0].get("test") if observations else None
        for name, record in row["variants"].items():
            grade_variant(record, test, variants[name])
        eligible = bool(reference.get("behavioral_candidate") and reference.get("p2p", {}).get("passed"))
        row.update(panel_metrics(variants, row["variants"], eligible))
    if "developer_reference" in report:
        reference = report["developer_reference"]
        if reference["instance"] != report["instance"]:
            raise ValueError("Developer evidence and panel target different instances")
        for variant in variants.values():
            developer = variant.get("developer", {})
            if not developer:
                continue
            expected = {"instance": report["instance"], "image_id": report.get("image_id"),
                        "developer_patch_sha256": reference.get("developer_patch_sha256"),
                        "variant_sha256": variant.get("sha256")}
            if any(key in developer and value != developer[key] for key, value in expected.items()):
                raise ValueError("Developer observation provenance does not match the measured variant")
            # Old derived values must not survive if raw events or selectors have disappeared.
            developer.pop("outcomes", None)
        measured = {}
        for test in reference.get("developer_tests", reference.get("developer_relevant_tests", [])):
            records = {}
            for name, variant in variants.items():
                developer = variant.get("developer", {})
                if developer.get("status") != "measured" or not developer.get("observations"):
                    continue
                record = {"observations": selector_observations(developer["observations"], test)}
                grade_variant(record, test, variant)
                records[name] = record
                developer.setdefault("outcomes", {})[test] = record["outcome"]
            # Historical reports with no shared reference gate retain diagnostic
            # variant outcomes, but cannot acquire a qualified score by rescoring.
            eligible = None
            if "reference_by_selector" in reference and "p2p" in reference:
                eligible = bool(reference["reference_by_selector"].get(test, {}).get("behavioral_candidate")
                                and reference["p2p"].get("passed"))
            measured[test] = {**panel_metrics(variants, records, eligible), "variants": {
                key: {k: v for k, v in rec.items() if k != "observations"} for key, rec in records.items()}}
        report["developer_scores"] = measured
    calibrated = all(v.get("status") == "calibrated" for v in variants.values())
    report["status"] = "complete" if calibrated else "incomplete_panel"
    return report


def discriminate(args):
    entries = read_frozen(args.frozen)
    instance_id = json.loads(args.panel.read_bytes())["instance"]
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
        from .verified import load_public, prepare_verified
        row, = load_public(args.cache, [instance_id])
        reports = [json.loads((args.frozen / entry["report"]).read_bytes()) for entry in matching]
        images = {(r.get("image_id") or r["image"], r.get("image_source", "published")) for r in reports}
        if len(images) != 1:
            raise ValueError("Compare candidates from the same immutable environment in a discrimination panel")
        pinned, source = images.pop()
        with prepare_verified(args.cache, row, pinned=pinned, source=source) as (_, sandbox, options):
            for option in options:
                sandbox.native_panel = option
                if all(sandbox.observe(side, b"", "panel")["status"] == "passed" for side in ("base", "head")):
                    break
            else:
                raise ValueError("No passing preexisting official test panel")
            report = measure(sandbox, args.panel, args.frozen, matching, developer)
    else:
        with prepare(args.cache, Instance.load(instance_id)) as case:
            report = measure(Sandbox(case, args.image), args.panel, args.frozen, matching, developer)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "discrimination.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "complete" else 1
