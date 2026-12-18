"""Load public Verified inputs and provision reproducible snapshots."""

import re
import shutil
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..cache import materialize
from ..repository.case import Case, fetch, prepare_coverage
from ..artifacts import sha
from .images import PLATFORM, recipe, resolve
from ..observability import span
from ..repository.panels import proposals
from ..repository.patch_coordinates import apply_patch
from ..execution.sandbox import Sandbox, added_lines
from ..research.study import VERIFIED_PARQUET_SHA256
from .build_artifacts import provision_artifacts
from .image_cache import image_lease
from .issue_text import present_issue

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
    issue_full: str = field(default="", repr=False)
    repo: str = ""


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


def image_run(image, *args, mounts=(), timeout=120, **kwargs):
    command = ["docker", "run", "--rm", "--pull=never", "--platform", PLATFORM, "--network", "none"]
    if mounts:
        command.extend(["--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
                        "--security-opt", "no-new-privileges", "--pids-limit", "256", "--memory", "4g",
                        "--cpus", "4", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=3g", "--env", "HOME=/tmp"])
    for source, target in mounts:
        command.extend(["--mount", f"type=bind,source={source.resolve()},target={target},readonly"])
    return subprocess.run([*command, image, *args], timeout=timeout, check=True, **kwargs)


def mode_only_changes(raw_delta):
    changes = [line.partition("\t")[0].split() for line in raw_delta.splitlines()]
    return bool(changes) and all(
        len(fields) == 5 and {fields[0].lstrip(":"), fields[1]} == {"100644", "100755"}
        and fields[2] == fields[3] and fields[4] == "M" for fields in changes
    )


@contextmanager
def prepare_verified(cache, row, pull=False, *, source="published", policy="missing", pinned=None):
    spec = recipe(cache, row, source)
    policy = "refresh" if pull else policy
    with image_lease(cache, spec.instance_image_key, source, policy) as register:
        with span("image.resolve", source=source, policy=policy) as fields:
            image = resolve(cache, spec, source=source, policy=policy, pinned=pinned)
            fields.update(action=image.action, image_id=image.image_id)
        register(image)
        with _snapshot(cache, row, image) as prepared:
            yield prepared


@contextmanager
def _snapshot(cache, row, image):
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
        with tarfile.open(archive) as snapshot:
            snapshot.extractall(base, filter="data")
        shutil.copytree(base, head)
        patch = row["patch"]
        aligned = apply_patch(head, patch)
        with span("image.build_artifacts", instance=row["instance_id"]) as fields:
            artifacts = provision_artifacts(cache, image_run, image_id, PYTHON, row["repo"],
                                            revision, base, head, patch)
            fields["outcome"] = "available" if artifacts else "not_required"
        library = root / "coverage"
        version = image_run(image_id, PYTHON, "-c",
                            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
                            capture_output=True, text=True).stdout.strip()
        major, minor = (int(part) for part in version.split(".")[:2])
        coverage_error = prepare_coverage(cache, (major, minor), library)
        changed = added_lines(aligned or patch)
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
        presented = present_issue(issue)
        task = PublicTask(row["instance_id"], revision, presented, sorted(context), issue_full=issue, repo=row["repo"])
        case = Case(task, base, head, library, patch, coverage_error, aligned_patch=aligned)
        sandbox = Sandbox(case, image_id, platform=PLATFORM, python=PYTHON,
                          native_panel=options[0] if options else None)
        sandbox.provisioning = {
            **asdict(image), "source_archive_cache_hit": hit, "source_tree": base_tree,
            "issue_text": {"total_chars": len(issue), "presented_chars": len(presented), "elided": presented != issue},
        }
        if artifacts:
            sandbox.provisioning["build_artifacts"] = artifacts
        yield image.reference, sandbox, options
