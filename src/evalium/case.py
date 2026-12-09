"""Load only public generation inputs and materialize two source revisions."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile

from .cache import materialize

INSTANCE = "psf__requests-1142"
MANIFESTS = Path(__file__).with_name("cases")
COVERAGE_URL = "https://files.pythonhosted.org/packages/fb/b2/f655700e1024dec98b10ebaafd0cedbc25e40e4abe62a3c8e2ceef4f8f0a/coverage-7.6.12-py3-none-any.whl"
COVERAGE_HASH = "eb8668cfbc279a536c633137deeb9435d2962caec279c3f8cf8b91fff6ff8953"


@dataclass(frozen=True)
class Instance:
    instance_id: str
    repo: str
    base_commit: str
    issue: str
    dataset_revision: str
    archive_sha256: str
    patch_sha256: str
    panel: list[str]
    context: list[str]
    expected_base_status: str
    expected_base_exception: str

    @classmethod
    def load(cls, instance_id: str):
        if not instance_id or Path(instance_id).name != instance_id or instance_id not in available_cases():
            raise ValueError(f"Unknown instance: {instance_id}")
        return cls(**json.loads((MANIFESTS / f"{instance_id}.json").read_text()))


def available_cases():
    return sorted(path.stem for path in MANIFESTS.glob("*.json"))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path, name: str, url: str, expected: str) -> Path:
    def download(stream):
        with urlopen(url, timeout=90) as response:
            shutil.copyfileobj(response, stream)
    target, _ = materialize(cache / name, download, expected=expected)
    return target



@dataclass(frozen=True)
class Case:
    instance: Instance
    base: Path
    head: Path
    coverage_lib: Path
    patch: str


@contextmanager
def prepare(cache: Path, instance: Instance, *, production_patch: bytes | None = None):
    base_commit = instance.base_commit
    source = f"https://codeload.github.com/{instance.repo}/tar.gz/{base_commit}"
    archive = fetch(cache, f"{base_commit}.tar.gz", source, instance.archive_sha256)
    wheel = fetch(cache, "coverage-7.6.12.whl", COVERAGE_URL, COVERAGE_HASH)
    patch = production_patch if production_patch is not None else (MANIFESTS / f"{instance.instance_id}.patch").read_bytes()
    if sha(patch) != instance.patch_sha256:
        raise ValueError("Unexpected production patch")
    with tempfile.TemporaryDirectory(prefix="evalium-") as tmp:
        root = Path(tmp)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        base = root / f"{instance.repo.split('/')[-1]}-{base_commit}"
        head = root / "head"
        shutil.copytree(base, head)
        subprocess.run(["git", "apply", "-"], input=patch, cwd=head, check=True)
        coverage_lib = root / "coverage-lib"
        with zipfile.ZipFile(wheel) as dist:
            dist.extractall(coverage_lib)
        yield Case(instance, base, head, coverage_lib, patch.decode())
