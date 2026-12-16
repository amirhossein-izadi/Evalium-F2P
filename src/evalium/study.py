"""Freeze generated tests before accessing developer test patches."""
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

from .case import Instance, available_cases, prepare, sha
from .coverage import stable_coverage
from .environments.evidence import replay_options
from .images import reported_image_pin
from .observability import span
from .sandbox import Sandbox, reference_verdict

VERIFIED_PARQUET_SHA256 = "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd"


def freeze(paths: list[Path], output: Path, cache: Path = Path(".evalium-cache")):
    rows = []
    for source in paths:
        report_bytes = (source / "report.json").read_bytes()
        report = json.loads(report_bytes)
        generation = report.get("generation")
        if not generation:
            raise ValueError(f"Expected generation evidence at {source}")
        candidate = (source / "selected.py").read_bytes()
        if sha(candidate) != report["candidate_sha256"]:
            raise ValueError(f"Candidate hash mismatch at {source}")
        instance_id = report["instance"]
        if instance_id in available_cases():
            task = Instance.load(instance_id)
            expected = (task.base_commit, task.patch_sha256, task.dataset_revision)
        else:
            from .verified import DATASET_REVISION, load_public
            public, = load_public(cache, [instance_id])
            expected = public["base_commit"], sha(public["patch"].encode()), DATASET_REVISION
        provenance = report["base_commit"], report["patch_sha256"], report.get("dataset_revision", expected[2])
        if provenance != expected:
            raise ValueError(f"Generation revision mismatch at {source}")
        rows.append((report_bytes, candidate, generation, instance_id))
    keys = {(i, g["model"], g.get("arm", "guided" if g["guided"] else "baseline")) for _, _, g, i in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate instance, model, and arm")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for index, (report_bytes, candidate, generation, instance_id) in enumerate(rows, start=1):
        test_name = f"candidate-{index}.py"
        report_name = f"report-{index}.json"
        (output / test_name).write_bytes(candidate)
        (output / report_name).write_bytes(report_bytes)
        entries.append({
            "instance": instance_id, "model": generation["model"], "guided": generation["guided"],
            "arm": generation.get("arm", "guided" if generation["guided"] else "baseline"),
            "candidate": test_name, "candidate_sha256": sha(candidate),
            "report": report_name, "report_sha256": sha(report_bytes),
        })
    (output / "freeze.json").write_text(json.dumps(entries, indent=2) + "\n")


def read_frozen(root: Path):
    rows = json.loads((root / "freeze.json").read_text())
    if not rows:
        raise ValueError("Freeze manifest contains no generated tests")
    seen = set()
    for row in rows:
        key = (row["instance"], row["model"], row.get("arm", "guided" if row["guided"] else "baseline"))
        if key in seen:
            raise ValueError("Duplicate frozen instance, model, and arm")
        seen.add(key)
        for name in ("candidate", "report"):
            filename = row[name]
            path = root / filename
            if (Path(filename).name != filename or path.is_symlink() or not path.is_file()
                    or sha(path.read_bytes()) != row[f"{name}_sha256"]):
                raise ValueError(f"Frozen {name} failed verification")
        report = json.loads((root / row["report"]).read_bytes())
        generation = report.get("generation") or {}
        arm = "guided" if row["guided"] else "baseline"
        if (row["instance"] != report.get("instance") or
                row["candidate_sha256"] != report.get("candidate_sha256") or
                row["model"] != generation.get("model") or row["guided"] != generation.get("guided") or
                row.get("arm", arm) != generation.get("arm", arm)):
            raise ValueError("Frozen manifest disagrees with generation report")
    return rows


def coverage_summary(generated: dict, developer: dict):
    if set(generated) != set(developer):
        raise ValueError("Measured changed files differ between test origins")
    def points(values):
        return {tuple(v) if isinstance(v, list) else v for v in values}
    results = {}
    for path, counts in developer.items():
        eligible = points(counts["eligible"])
        if points(generated[path]["eligible"]) != eligible:
            raise ValueError(f"Executable changed-line sets do not match for {path}")
        agent_hits = points(generated[path]["hit"])
        human_hits = points(counts["hit"])
        results[path] = {
            "eligible": sorted(eligible), "shared": sorted(agent_hits & human_hits),
            "generated_only": sorted(agent_hits - human_hits),
            "developer_only": sorted(human_hits - agent_hits),
        }
    return results


@contextmanager
def comparison_sandbox(instance_id, cache, image, official, *, pinned=None, source="published", reports=()):
    if official:
        from .verified import load_public, prepare_verified
        public, = load_public(cache, [instance_id])
        with prepare_verified(cache, public, pinned=pinned, source=source) as (_, sandbox, options):
            options = replay_options(sandbox, options, reports)
            sandbox.native_panel = options[0] if options else None
            yield sandbox, sandbox.native_panel or {}
    else:
        with prepare(cache, Instance.load(instance_id)) as case:
            yield Sandbox(case, image), {"pytest": case.instance.panel, "options": []}


def compare_instance(frozen, rows, original, sandbox, native):
    instance_id = original["instance_id"]
    if sandbox.case.instance.instance_id != instance_id or any(row["instance"] != instance_id for row in rows):
        raise ValueError("Frozen tests and developer patch target different instances")
    selectors = json.loads(original["FAIL_TO_PASS"])
    patch = original["test_patch"].encode()
    report = {"instance": instance_id, "developer_patch_sha256": sha(patch),
              "developer_tests": selectors, "image_id": sandbox.image}
    from .developer_selectors import (
        developer_panel,
        frozen_patch_paths,
        selector_observations,
    )
    paths = frozen_patch_paths(sandbox.case.base, patch)
    # A test patch with overlapping production changes cannot provide an
    # apples-to-apples coverage comparison. Keep it in the ledger for review.
    if any(path in sandbox.changed for path in paths):
        return {**report, "status": "developer_patch_overlaps_measured_production"}
    case = sandbox.case
    observations = {}
    with tempfile.TemporaryDirectory(prefix="evalium-human-") as tmp:
        snapshots = {revision: Path(tmp) / revision for revision in ("head", "base")}
        head = snapshots["head"]
        for revision, snapshot in snapshots.items():
            shutil.copytree(getattr(case, revision), snapshot, symlinks=True)
            applied = subprocess.run(["git", "apply", "-"], cwd=snapshot, input=patch, capture_output=True)
            if applied.returncode:
                return {**report, "status": "developer_patch_apply_failed", "revision": revision}
        # Benchmark aliases are resolved once on the patched reference and reused on base.
        selection = developer_panel(native, selectors, changed_files=paths, root=head)
        if selection is None:
            return {**report, "status": "unsupported_developer_selectors"}
        workers = {}
        for revision, snapshot in snapshots.items():
            workers[revision] = Sandbox(replace(case, **{revision: snapshot}), sandbox.image,
                                        platform=sandbox.platform, python=sandbox.python,
                                        native_panel=selection)
            observations[revision] = [workers[revision].observe(revision, b"", "panel") for _ in range(3)]
        expected = set(selectors)
        per_selector = {name: {
            revision: selector_observations(observations[revision], name) for revision in ("base", "head")
        } for name in selectors}

        def stable_calls(revision, statuses):
            return {name for name, sides in per_selector.items()
                    if all(obs["status"] in statuses for obs in sides[revision])}

        failure_statuses = {"assertion_failure", "error"}
        base_failed = stable_calls("base", failure_statuses)
        unavailable = {"unmeasured", "runner_error", "setup_error", "nonstandard_outcome"}
        observation_gaps = {
            revision: sorted(name for name, sides in per_selector.items()
                             if any(obs["status"] in unavailable for obs in sides[revision]))
            for revision in ("base", "head")
        }
        skipped = {
            revision: {
                kind: sorted(name for name, sides in per_selector.items()
                             if any(obs["status"] == event for obs in sides[revision]))
                for kind, event in (("whole_test", "skipped"), ("subtest", "subtest_skipped"))
            }
            for revision in ("base", "head")
        }
        head_failures = sorted(name for name, sides in per_selector.items()
                               if any(obs["status"] in failure_statuses for obs in sides["head"]))
        head_passed = stable_calls("head", {"passed"})
        reference = {
            name: reference_verdict([
                obs for revision in ("base", "head")
                for obs in sides[revision]
            ], case.instance) for name, sides in per_selector.items()
        }
        relevant = sorted(name for name, score in reference.items() if score["behavioral_candidate"])
        p2p = {"passed": None, "status": "not_run_no_eligible_selector"}
        if relevant:
            relevant_selection = developer_panel(native, relevant, changed_files=paths, root=head)
            clean = [sandbox.observe(revision, b"", "panel") for revision in ("base", "head")]
            workers["head"].native_panel = {"preexisting": native, "selected": relevant_selection}
            joint = workers["head"].observe("head", b"", "developer_combined")
            p2p = {"baseline": clean, "with_candidate": joint,
                   "passed": all(r["status"] == "passed" for r in clean)
                   and joint["status"] == "passed" and joint.get("panel", {}).get("status") == "passed"}
            p2p["status"] = "passed" if p2p["passed"] else "failed"
            if not p2p["passed"]:
                relevant = []
        comparable = []
        if relevant:
            if set(relevant) == expected:
                comparable = observations["head"]
            else:
                workers["head"].native_panel = relevant_selection
                comparable = [workers["head"].observe("head", b"", "panel") for _ in range(3)]
        measures = ("changed_lines", "changed_branches", "test_body_changed_lines", "test_body_changed_branches")
        human_coverage = {measure: stable_coverage(comparable, measure) for measure in measures}
        from .native_runner.recipes import COMMAND_RUNNERS
        from .native_runner.selectors import unittest_source_selector
        from .review import test_excerpt

        resolved = dict(observations["head"][0].get("resolved_selectors", {}))
        if labels := selection.get("unittest_selectors"):
            search_root = COMMAND_RUNNERS[selection["family"]]["unittest_search_root"]
            for name, label in labels.items():
                resolved[name] = unittest_source_selector(head, label, search_root=search_root) or name
        review_sources = {
            name: test_excerpt(head, resolved.get(name, name), changed_files=paths)
            for name in relevant
        }
    generated = []
    for row in rows:
        stored = json.loads((frozen / row["report"]).read_bytes())
        if ((stored.get("image_id") or stored.get("image")) != sandbox.image or
                stored["base_commit"] != case.instance.base_commit or
                stored["patch_sha256"] != sha(case.patch.encode())):
            generated.append({**row, "status": "generation_provenance_mismatch"})
            continue
        replay = sandbox.verify((frozen / row["candidate"]).read_bytes(), repeats=3)
        heads = [ob for ob in replay["observations"] if ob["revision"] == "head"]
        overlaps = {}
        for metric in measures:
            g = stable_coverage(heads, metric)
            h = human_coverage[metric]
            overlaps[metric] = (coverage_summary(g, h) if replay["behavioral_candidate"]
                                and g is not None and h is not None else None)
        generated.append({**row, "status": "replayed", "replay": replay, "coverage_overlap": overlaps["changed_lines"],
                          "coverage_overlap_by_scope": overlaps})
    status = "incomplete_developer_observations" if any(observation_gaps.values()) else "evaluated"
    return {**report, "developer_observation_schema": 2, "status": status,
            "developer_repeatable_outcome_flip": bool(relevant),
            "review_sources": review_sources, "developer_relevant_tests": relevant,
            "developer_head_failures": head_failures, "developer_observation_gaps": observation_gaps,
            "developer_skips": skipped,
            "developer_without_stable_head_pass": sorted(expected - head_passed),
            "developer_without_stable_base_failure": sorted(expected - base_failed),
            "developer_base_passes": sorted(stable_calls("base", {"passed"})),
            "developer": observations, "reference_by_selector": reference, "p2p": p2p,
            "relevant_subset_head": comparable, "generated": generated}


def _compare_original(frozen, rows, original, cache, image, official):
    """Keep all arms for one PR together and honor separate image identities."""
    instance_id = original["instance_id"]
    groups = {}
    for row in rows:
        record = json.loads((frozen / row["report"]).read_bytes())
        identity = (record.get("image_id") or record["image"], record.get("image_source", "published"))
        groups.setdefault(identity, []).append((row, record))
    results = []
    with span("postfreeze.developer", instance=instance_id):
        for (_, source), matches in groups.items():
            matched, reports = zip(*matches, strict=True)
            pinned = reported_image_pin(reports) if official else None
            with comparison_sandbox(instance_id, cache, image, official, pinned=pinned,
                                    source=source, reports=reports) as (sandbox, native):
                from .sandbox import replay_deadline

                replay_deadline(sandbox, reports)
                results.append(compare_instance(frozen, matched, original, sandbox, native))
    return results


def _ordered_comparisons(work, originals, jobs):
    """Docker isolates execution. Only the parent publishes, in dataset order."""
    if jobs == 1 or len(originals) < 2:
        yield from map(work, originals)
        return
    with ThreadPoolExecutor(max_workers=min(jobs, len(originals))) as pool:
        pending = [pool.submit(copy_context().run, work, original) for original in originals]
        try:
            for future in pending:
                yield future.result()
        finally:
            for future in pending:
                future.cancel()


def developer_rows(dataset: Path, ids):
    if sha(dataset.read_bytes()) != VERIFIED_PARQUET_SHA256:
        raise ValueError("Dataset checksum does not match the pinned SWE-bench Verified revision")
    import pyarrow.parquet as parquet

    originals = parquet.read_table(dataset, columns=["instance_id", "test_patch", "FAIL_TO_PASS"],
                                   filters=[("instance_id", "in", ids)]).to_pylist()
    if sorted(r["instance_id"] for r in originals) != ids:
        raise ValueError("Frozen cohort is missing from pinned dataset")
    return originals


def compare_developer(frozen: Path, dataset: Path, output: Path, cache: Path, image: str, official=False, *, jobs=1):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    rows = read_frozen(frozen)
    ids = sorted({r["instance"] for r in rows})
    originals = developer_rows(dataset, ids)
    output.mkdir(parents=True, exist_ok=False)
    by_instance = {instance: [] for instance in ids}
    for row in rows:
        by_instance[row["instance"]].append(row)

    def work(original):
        return _compare_original(frozen, by_instance[original["instance_id"]], original, cache, image, official)

    comparisons = []
    for group in _ordered_comparisons(work, originals, jobs):
        comparisons.extend(group)
        pending = output / "comparison.pending"
        pending.write_text(json.dumps(comparisons, indent=2) + "\n")
        pending.replace(output / "comparison.json")
