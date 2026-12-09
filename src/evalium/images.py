"""Resolve a published instance image or build the upstream layered recipe."""
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

from .cache import file_lock, materialize
from .case import sha

PLATFORM = "linux/amd64"


@dataclass(frozen=True)
class Image:
    reference: str
    image_id: str
    source: str
    action: str
    digests: list[str]
    base_image: str
    environment_image: str


def recipe(cache, row, source):
    from swebench.harness.test_spec.test_spec import TestSpec, make_test_spec

    fields = ("instance_id", "repo", "version", "base_commit", "environment_setup_commit")
    inputs = {k: row[k] for k in fields if row.get(k)}
    fingerprint = [version("swebench"), PLATFORM, source, inputs]
    key = sha(json.dumps(fingerprint, sort_keys=True).encode())
    def compile_recipe(stream):
        spec = make_test_spec({**inputs, "test_patch": "", "patch": ""},
                              namespace="swebench" if source == "published" else None, arch="x86_64")
        stream.write(json.dumps(asdict(spec)).encode())
    path, _ = materialize(cache / "recipes" / (key + ".json"), compile_recipe)
    return TestSpec(**json.loads(path.read_bytes()))


def inspect(reference):
    result = subprocess.run(["docker", "image", "inspect", reference], capture_output=True, text=True, timeout=30)
    if result.returncode:
        if "no such image" in result.stderr.lower() or "no such object" in result.stderr.lower():
            return None
        raise RuntimeError(f"Docker image inspection failed for {reference}: {result.stderr.strip()[:400]}")
    item, = json.loads(result.stdout)
    if (item["Os"], item["Architecture"]) != ("linux", "amd64"):
        raise ValueError(f"Expected {PLATFORM} for {reference}, found {item['Os']}/{item['Architecture']}")
    return item


def build_layers(spec):
    import docker
    from swebench.harness.docker_build import build_instance_images

    client = docker.from_env()
    try:
        _, failed = build_instance_images(client, [spec], force_rebuild=False, max_workers=1)
        if failed:
            raise RuntimeError(f"SWE-bench failed to build {spec.instance_image_key}")
    finally:
        client.close()


def resolve(cache: Path, spec, *, source="published", policy="missing", pinned=None):
    if source not in {"published", "build"} or policy not in {"missing", "cached", "refresh"}:
        raise ValueError("Invalid image source or cache policy")
    if source == "build" and policy == "refresh":
        raise ValueError("Image refresh applies to published tags")
    reference = spec.instance_image_key
    locks = cache / "images"
    # Upstream builds can share base and environment tags across instances.
    owner = "upstream-build" if source == "build" else sha(reference.encode())
    with file_lock(locks / (owner + ".lock")):
        item = inspect(pinned or reference)
        action = "cache_hit"
        if item is None or (policy == "refresh" and not pinned):
            if policy == "cached" or pinned:
                raise ValueError(f"Required cached image unavailable: {pinned or reference}")
            if source == "build":
                build_layers(spec)
                action = "built"
            else:
                subprocess.run(["docker", "pull", "--platform", PLATFORM, reference], check=True, timeout=3600)
                action = "pulled"
            item = inspect(reference)
            if item is None:
                raise RuntimeError(f"Image provisioning did not produce {reference}")
        if pinned and item["Id"] != pinned:
            raise ValueError(f"Expected immutable image {pinned}, found {item['Id']}")
        return Image(reference, item["Id"], source, action, item.get("RepoDigests") or [],
                     spec.base_image_key, spec.env_image_key)
