"""PR-aware evaluation on pinned SWE-bench Verified instance environments."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

from .observability import span
from .cache import materialize
from .images import PLATFORM, recipe, resolve
from .case import Case, coverage_wheel, fetch, sha
from .panels import proposals
from .sandbox import Sandbox, added_lines
from .study import VERIFIED_PARQUET_SHA256
from .results import summarize, write_json


PYTHON = "/opt/miniconda3/envs/testbed/bin/python"
DATASET_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
DATASET_URL = (
    "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/"
    + DATASET_REVISION + "/data/test-00000-of-00001.parquet"
)
PUBLIC_COLUMNS = ["instance_id", "repo", "version", "base_commit", "problem_statement", "patch"]


@dataclass(frozen=True)
class PublicTask:
    instance_id: str
    base_commit: str
    issue: str
    context: list[str]
    panel: tuple[str, ...] = ()


def protocol_revision(refinement, has_writer_settings):
    # Older plans retain their recorded revision and remain resumable.
    return 9 if has_writer_settings or refinement == "repair_probe" else 8


def load_public(cache, ids):
    import pyarrow.parquet as pq

    dataset = fetch(cache, "verified.parquet", DATASET_URL, VERIFIED_PARQUET_SHA256)
    columns = PUBLIC_COLUMNS.copy()
    if "environment_setup_commit" in pq.read_schema(dataset).names:
        columns.append("environment_setup_commit")
    rows = pq.read_table(dataset, columns=columns, filters=[("instance_id", "in", ids)]).to_pylist()
    found = {row["instance_id"]: row for row in rows}
    if set(ids) != set(found):
        raise ValueError(f"Unknown Verified IDs: {sorted(set(ids) - set(found))}")
    return [found[instance_id] for instance_id in ids]


def image_run(image, *args, **kwargs):
    return subprocess.run(
        ["docker", "run", "--rm", "--pull=never", "--platform", PLATFORM, "--network", "none", image, *args],
        timeout=120, check=True, **kwargs,
    )


def mode_only_changes(raw_delta):
    changes = [line.partition("\t")[0].split() for line in raw_delta.splitlines()]
    return bool(changes) and all(
        len(fields) == 5 and {fields[0].lstrip(":"), fields[1]} == {"100644", "100755"}
        and fields[2] == fields[3] and fields[4] == "M" for fields in changes
    )


@contextmanager
def prepare_verified(cache, row, pull=False, *, source="published", policy="missing", pinned=None):
    import zipfile

    spec = recipe(cache, row, source)
    with span("image.resolve", source=source, policy=policy) as fields:
        image = resolve(cache, spec, source=source, policy="refresh" if pull else policy, pinned=pinned)
        fields.update(action=image.action, image_id=image.image_id)
    image_id = image.image_id
    revision = row["base_commit"]
    # An instance image can add a SWE-bench commit without changing the source tree.
    checkout, image_tree, base_tree = image_run(
        image_id, "git", "-C", "/testbed", "rev-parse", "HEAD", "HEAD^{tree}",
        f"{revision}^{{tree}}", capture_output=True, text=True,
    ).stdout.splitlines()
    if image_tree != base_tree:
        # Some published images check out a later environment-setup commit (or
        # chmod the checkout during setup). The evaluated trees always come from
        # `git archive <revision>` below, so provenance is established by the
        # revision object itself: it must be present in the image repository and
        # be the checkout's ancestor (or differ only by file modes).
        def _present(*args):
            try:
                image_run(image_id, *args, capture_output=True, text=True)
            except subprocess.CalledProcessError:
                return False
            return True

        present = _present("git", "-C", "/testbed", "cat-file", "-e", f"{revision}^{{tree}}")
        ancestor = present and _present("git", "-C", "/testbed", "merge-base", "--is-ancestor", revision, checkout)
        mode_only = False
        if present and not ancestor:
            delta = image_run(image_id, "git", "-C", "/testbed", "diff", "--raw", "--no-abbrev",
                              "--no-renames", revision, checkout, capture_output=True, text=True).stdout
            mode_only = mode_only_changes(delta)
        if not (present and (ancestor or mode_only)):
            raise ValueError(f"Image source tree differs from the dataset base: {checkout}")
    with tempfile.TemporaryDirectory(prefix="evalium-verified-") as tmp:
        root = Path(tmp)
        key = sha(f"{image_id}/{revision}/{base_tree}".encode())
        def export(stream):
            image_run(image_id, "git", "-C", "/testbed", "archive", revision, stdout=stream)
        archive, hit = materialize(cache / "sources" / f"{key}.tar", export)
        base, head = root / "base", root / "head"
        base.mkdir()
        with tarfile.open(archive) as source:
            source.extractall(base, filter="data")
        shutil.copytree(base, head)
        patch = row["patch"]
        subprocess.run(["git", "apply", "-"], input=patch.encode(), cwd=head, check=True)
        library = root / "coverage"
        version = image_run(image_id, PYTHON, "-c",
                            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
                            capture_output=True, text=True).stdout.strip()
        major, minor = (int(part) for part in version.split(".")[:2])
        wheel = coverage_wheel(cache, (major, minor))
        with zipfile.ZipFile(wheel) as dist:
            dist.extractall(library)
        changed = added_lines(patch)
        options = proposals(row, base)
        context = {path for path in changed if (head / path).is_file()}
        context.update(option["target"].split("::")[0] for option in options)
        for name in changed:
            parent = Path(name).parent
            local_tests = sorted((head / parent / "tests").glob("test_*.py"))
            context.update(str(p.relative_to(head)) for p in local_tests[:18] if p.is_file())
        for path in ("README.md", "README.rst"):
            if (head / path).is_file():
                context.add(path)
        issue = re.sub(r"https?://[^\s)>]+", "[link omitted]", row["problem_statement"])
        task = PublicTask(row["instance_id"], revision, issue[:12000], sorted(context))
        case = Case(task, base, head, library, patch)
        sandbox = Sandbox(case, image_id, platform=PLATFORM, python=PYTHON,
                          native_panel=options[0] if options else None)
        sandbox.provisioning = {**asdict(image), "source_archive_cache_hit": hit, "source_tree": base_tree}
        yield image.reference, sandbox, options


def evaluate_instance(args, row, case_dir, provider, control):
    from .evaluation import final_score
    from .benchmark import MATCHED_CALLS, run_paired

    case_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    record = {"instance": row["instance_id"], "dataset_revision": DATASET_REVISION, "runs": [],
              "issue_has_python_test_definition": bool(re.search(r"^\s*def test_[A-Za-z0-9_]+\s*\(", row.get("problem_statement", ""), re.M)),
              "base_commit": row["base_commit"], "phase": "prepare_environment", "status": "running"}
    def checkpoint():
        record["seconds"] = round(time.monotonic() - started, 3)
        write_json(case_dir / "result.json", record)

    checkpoint()
    try:
        pins = getattr(args, "image_pins", None)
        locked = json.loads(pins.read_text()) if pins and pins.exists() else {}
        with prepare_verified(args.cache, row, args.pull, source=args.image_source, policy=args.image_policy,
                              pinned=locked.get(row["instance_id"])) as (image, sandbox, options):
            if pins and row["instance_id"] not in locked:
                locked[row["instance_id"]] = sandbox.image
                write_json(pins, locked)
            record.update(image_source=args.image_source, provisioning=sandbox.provisioning, image=image, image_id=sandbox.image, base_commit=row["base_commit"],
                          patch_sha256=sha(row["patch"].encode()), phase="preflight")
            record["panel_attempts"] = []
            record["status"] = "no_preexisting_test_found" if not options else "preflight_failed"
            for option in options:
                sandbox.native_panel = option
                observations = [sandbox.observe(side, b"", "panel") for side in ("base", "head")]
                record["panel_attempts"].append({"panel": option, "observations": observations})
                checkpoint()
                if all(r["status"] == "passed" for r in observations):
                    record.update(status="ready", preflight=observations, panel=option)
                    break
            if record["status"] == "ready" and args.control:
                candidate = control
                record.update(phase="control", control_sha256=sha(candidate))
                checkpoint()
                record["control"] = final_score(sandbox, candidate, audit=getattr(args, "audit_control", False))
                if not (record["control"]["behavioral_candidate"] and record["control"]["p2p"]["passed"]):
                    record["status"] = "control_failed"
                checkpoint()
            if record["status"] == "ready" and provider:
                record.update(phase="paired_generation")
                checkpoint()
                record["runs"] = run_paired(sandbox, provider, case_dir, {
                    key: record[key] for key in (
                        "instance", "dataset_revision", "base_commit", "patch_sha256", "image", "image_id", "image_source"
                    )
                }, preflight_head=next(ob for ob in record["preflight"] if ob["revision"] == "head"),
                   contrast=args.contrast, contrast_mode=args.contrast_mode, judge=getattr(args, "judge", False),
                   calls_per_stage=getattr(args, "calls_per_stage", None) or MATCHED_CALLS,
                   refinement_protocol=getattr(args, "refinement_protocol", "legacy"), base_examples=args.base_examples,
                   prompt_profile=args.prompt_profile, evidence_router=getattr(args, "evidence_router", None))
                record["solved_by_arm"] = {
                    arm["arm"]: bool(arm.get("behavioral_candidate") and arm.get("p2p"))
                    for arm in record["runs"]
                }
            if record["status"] == "ready":
                record["phase"] = "complete"
    except Exception as exc:
        record["status"] = "error"
        record["error_type"] = type(exc).__name__
        if isinstance(exc, ValueError):
            record["detail"] = str(exc)
        elif isinstance(exc, subprocess.CalledProcessError):
            record["exit_code"] = exc.returncode
            record["executable"] = exc.cmd[0]
    record["finished"] = True
    checkpoint()
    return record


def verified(args, output):
    from .generation.prompts import prompt_manifest
    from .cohort import cohort_directory, recovery_record
    from .provider import Provider

    if len(args.instances) != len(set(args.instances)):
        raise ValueError("Each Verified instance must appear once")
    with span("dataset.public"):
        rows = load_public(args.cache, args.instances)
    control = args.control.read_bytes() if args.control else None
    from .benchmark import MATCHED_CALLS, generation_arms
    arms = generation_arms(contrast=args.contrast, judge=getattr(args, "judge", False),
                           refinement_protocol=getattr(args, "refinement_protocol", "legacy")) if args.generate else []
    writer_settings = getattr(args, "writer_settings", None)
    refinement = getattr(args, "refinement_protocol", "legacy")
    revision = protocol_revision(refinement, writer_settings is not None)
    spec = {"protocol_revision": revision, "instances": args.instances, "dataset_revision": DATASET_REVISION, "arms": arms,
            "base_examples": args.base_examples if args.generate else None,
            **({"evidence_router": args.evidence_router} if args.generate and getattr(args, "evidence_router", None) else {}),
            "prompts": prompt_manifest(args.prompt_profile, getattr(args, "refinement_protocol", "legacy"), "judge" in arms) if args.generate else None,
            "contrast_mode": args.contrast_mode if args.contrast else None,
            "model": args.model if args.generate else None, "budget_usd": args.budget_usd,
            "control_sha256": sha(control) if control is not None else None}
    if writer_settings is not None:
        spec["writer_settings"] = writer_settings
    if refinement != "legacy":
        spec["refinement_protocol"] = refinement
    if "judge" in arms or refinement != "legacy":
        calls = getattr(args, "calls_per_stage", None) or MATCHED_CALLS
        spec["review_protocol"] = {"stage_call_limit": calls, "draft_call_limit": calls, "direct_draft": True,
                                   "reviewer_shares_writer_budget": "judge" in arms}
    if refinement == "repair_probe":
        spec["review_protocol"]["shared_repair_call_limit"] = 1
        spec["review_protocol"]["repair_within_draft_limit"] = True
    spec["image_source"] = getattr(args, "image_source", "published")
    spec["sandbox"] = {"network": "none", "read_only": True, "user": "65534:65534",
                       "memory_limit": "256m", "cpus": 1, "pids_limit": 64,
                       "timeout_seconds": 60, "tmpfs_mb": 16}
    spec["host"] = {"platform": platform.platform(), "machine": platform.machine(),
                    "cpu_count": os.cpu_count(), "python": platform.python_version()}
    output = output.resolve()
    with cohort_directory(output, args.resume):
        manifest_path = output / "cohort.json"
        previous = json.loads(manifest_path.read_text()) if args.resume else {}
        if args.resume and any(previous.get(k, "published" if k == "image_source" else None) != v for k, v in spec.items()):
            raise ValueError("Resume requires the original cohort, model, intervention, budget and control")
        records = {}
        if args.resume:
            for instance in args.instances:
                record = recovery_record(output / instance, arms)
                if record is not None:
                    records[instance] = record
        remaining = len(rows) - len(records)
        provider = None
        reservation = previous.get("estimated_reservation_usd")
        if args.generate and remaining:
            with span("model.catalog"):
                if writer_settings is None:
                    provider = Provider.load(args.model, args.secrets_file)
                else:
                    provider = Provider.load(args.model, args.secrets_file, writer_settings=writer_settings)
            settings = provider.runtime_settings()
            if revision == 8 and settings.get("writer_thinking") == "default":
                settings.pop("writer_thinking")
            if args.resume and previous.get("model_settings") != settings:
                raise ValueError("Resume requires the original recorded token limits and reasoning settings")
            spec["model_settings"] = settings
            if getattr(args, "calls_per_stage", None) or refinement == "historical" or (revision >= 9 and "review_protocol" in spec):
                limits = spec["review_protocol"]
                calls = limits["draft_call_limit"] + len(arms) * limits["stage_call_limit"]
                rate = provider.reserved_dispatch_cost_usd(calls)
            else:
                rate = provider.reserved_cost_usd(len(arms))
            if not args.resume:
                reservation = rate * len(rows)
            if reservation is None or not math.isfinite(reservation) or reservation < 0:
                raise ValueError("Invalid estimated reservation for the cohort")
            # Leave the original worst-case allowance for every completed slot.
            required = rate * remaining + reservation * len(records) / len(rows)
            if (args.budget_usd is None or not math.isfinite(args.budget_usd)
                    or not math.isfinite(required) or rate < 0 or required > args.budget_usd):
                raise ValueError(f"The estimated cohort reservation requires ${required:.4f}")
        if not args.resume:
            write_json(manifest_path, {**spec, "estimated_reservation_usd": reservation})
        def save():
            write_json(output / "verified.json", [records[i] for i in args.instances if i in records])
            write_json(output / "summary.json", summarize(output))

        save()
        for row in rows:
            instance = row["instance_id"]
            if instance not in records:
                with span("instance", instance=instance) as fields:
                    record = evaluate_instance(args, row, output / instance, provider, control)
                    fields.update(outcome=record["status"], phase=record["phase"], error_type=record.get("error_type"))
                    records[instance] = record
                save()
    return 0 if all(r["status"] == "ready" for r in records.values()) else 1


def evaluate_submission(args):
    """Use the benchmark evaluator on immutable input bytes from another agent."""
    from types import SimpleNamespace

    row, = load_public(args.cache, [args.instance_id])
    candidate = args.candidate.read_bytes()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "selected.py").write_bytes(candidate)
    settings = SimpleNamespace(cache=args.cache, pull=False, image_source=args.image_source,
                               image_policy=args.image_policy, control=True, audit_control=True)
    record = evaluate_instance(settings, row, output, None, candidate)
    score = record.get("control", {})
    write_json(output / "report.json", {
        "instance": row["instance_id"], "dataset_revision": DATASET_REVISION,
        "base_commit": row["base_commit"], "patch_sha256": sha(row["patch"].encode()),
        "candidate_sha256": sha(candidate), "image_id": record.get("image_id"),
        "image_source": args.image_source, "status": record["status"], "phase": record["phase"],
        "verdict": score.get("verdict", "environment_unavailable"), "score": score,
    })
    return 0 if record["status"] == "ready" else 1
