"""Load only public generation inputs and materialize two source revisions."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile

from .cache import materialize

INSTANCE = "psf__requests-1142"
MANIFESTS = Path(__file__).with_name("cases")
COVERAGE_URL = "https://files.pythonhosted.org/packages/fb/b2/f655700e1024dec98b10ebaafd0cedbc25e40e4abe62a3c8e2ceef4f8f0a/coverage-7.6.12-py3-none-any.whl"
COVERAGE_HASH = "eb8668cfbc279a536c633137deeb9435d2962caec279c3f8cf8b91fff6ff8953"
# The 7.6.12 pure Python wheel imports type[str], which fails on Python 3.8.
# Use the verified 7.4.4 wheel on 3.8 and coverage 6.2 on 3.6/3.7.
COVERAGE_WHEELS = {
    (3, 6): (
        "coverage-6.2-cp36.whl",
        "https://files.pythonhosted.org/packages/4c/0b/731e558a762ed89478e2badc388443b30ebb0a975c335ae60e24b52d5b00/coverage-6.2-cp36-cp36m-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_12_x86_64.manylinux2010_x86_64.whl",
        "9a2b5b52be0a8626fcbffd7e689781bf8c2ac01613e77feda93d96184949a98e",
    ),
    (3, 7): (
        "coverage-6.2-cp37.whl",
        "https://files.pythonhosted.org/packages/e2/78/e7f9f4e28c237f3909ed184939cae5bf19e6507459185286afcacb730578/coverage-6.2-cp37-cp37m-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_12_x86_64.manylinux2010_x86_64.whl",
        "cfd9386c1d6f13b37e05a91a8583e802f8059bebfccde61a418c5808dea6bbfa",
    ),
    (3, 8): (
        "coverage-7.4.4-cp38.whl",
        "https://files.pythonhosted.org/packages/ad/6a/7eebb71ebdf5e56b6da69e5ca8f05b743e054ce9d4dfd440dbcb3f9be0f0/coverage-7.4.4-cp38-cp38-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "a4cdc86d54b5da0df6d3d3a2f0b710949286094c3a6700c21e9015932b81447e",
    ),
}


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


def coverage_wheel_spec(python_version):
    """(filename, url, sha256) for a coverage wheel supporting the target Python."""
    version = tuple(python_version[:2])
    if version >= (3, 9):
        return "coverage-7.6.12.whl", COVERAGE_URL, COVERAGE_HASH
    if version in COVERAGE_WHEELS:
        return COVERAGE_WHEELS[version]
    raise ValueError(f"No coverage wheel for Python {version}")


def coverage_wheel(cache: Path, python_version) -> Path:
    name, url, digest = coverage_wheel_spec(python_version)
    return fetch(cache, name, url, digest)


def prepare_coverage(cache, python_version, directory):
    """Keep behavioral execution available if the pinned coverage wheel cannot be provisioned."""
    directory.mkdir()
    try:
        with zipfile.ZipFile(coverage_wheel(cache, python_version)) as dist:
            dist.extractall(directory)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return f"Coverage wheel unavailable for Python {python_version[0]}.{python_version[1]} ({type(exc).__name__})"
    return None


@dataclass(frozen=True)
class Case:
    instance: Instance
    base: Path
    head: Path
    coverage_lib: Path
    patch: str
    coverage_error: str | None = None
    sandbox_timeout_seconds: int = 60
    aligned_patch: str | None = None


@contextmanager
def prepare(cache: Path, instance: Instance, *, production_patch: bytes | None = None):
    base_commit = instance.base_commit
    source = f"https://codeload.github.com/{instance.repo}/tar.gz/{base_commit}"
    archive = fetch(cache, f"{base_commit}.tar.gz", source, instance.archive_sha256)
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
        from .patch_coordinates import apply_patch

        aligned = apply_patch(head, patch.decode())
        coverage_lib = root / "coverage-lib"
        coverage_error = prepare_coverage(cache, sys.version_info[:2], coverage_lib)
        yield Case(instance, base, head, coverage_lib, patch.decode(), coverage_error, aligned_patch=aligned)
