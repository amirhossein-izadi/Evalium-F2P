"""Build a relocatable source package with only the files needed by a worker."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("pyproject.toml", "uv.lock", "README.md", "src/evalium", "tests", "examples",
           "docker", "experiments", "docs/reproduce.md", "docs/verified-study.md", "docs/pr-selection-fa.md", "results",
           ".env.example", "tools/build_release.py", "tools/replay_requests.py", "tools/run_parallel.py",
           "tools/prepare_context_pilot.py")


def build(target):
    if target.exists():
        raise FileExistsError(target)
    paths = []
    for name in INCLUDE:
        p = ROOT / name
        if not p.exists():
            raise FileNotFoundError(p)
        paths.extend(sorted(p.rglob("*")) if p.is_dir() else [p])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "worker.tar.gz"
        with staging.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for path in paths:
                    if not path.is_file() or path.is_symlink() or "__pycache__" in path.parts or path.name == ".DS_Store":
                        continue
                    compressed_result = path.is_relative_to(ROOT / "results") and path.suffixes[-2:] == [".json", ".gz"]
                    if compressed_result:
                        with gzip.open(path, "rt", encoding="utf-8") as result:
                            json.load(result)
                    elif (path.parent == ROOT / "experiments/reviewer-calibration/results/spec-audit"
                          and path.name in {"baseline.jsonl", "guided.jsonl", "judge.jsonl"}):
                        with path.open() as predictions:
                            for line in predictions:
                                if set(json.loads(line)) != {"instance_id", "model_name_or_path", "model_patch"}:
                                    raise ValueError(f"Unexpected prediction fields: {path.name}")
                    elif path != ROOT / ".env.example" and path.suffix not in {".toml", ".lock", ".md", ".py", ".json", ".patch", ".Dockerfile"}:
                        raise ValueError(f"Unrecognized release file: {path.name}")
                    entry = archive.gettarinfo(str(path), arcname=str(Path("evalium") / path.relative_to(ROOT)))
                    entry.uid = entry.gid = entry.mtime = 0
                    entry.uname = entry.gname = ""
                    entry.mode = 0o644
                    with path.open("rb") as stream:
                        archive.addfile(entry, stream)
        os.link(staging, target)
    print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)


def build_layout(archive, target):
    """Write an OCI 1.1 source artifact which ORAS can publish or pull by digest."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        layout = Path(tmp) / "artifact"
        blobs = layout / "blobs/sha256"
        blobs.mkdir(parents=True)

        def encode(data):
            return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()

        def blob(data, media):
            digest = hashlib.sha256(data).hexdigest()
            (blobs / digest).write_bytes(data)
            return {"digest": "sha256:" + digest, "size": len(data), "mediaType": media}

        layer = blob(archive.read_bytes(), "application/vnd.evalium.worker.source.v1.tar+gzip")
        layer["annotations"] = {"org.opencontainers.image.title": "evalium-worker.tar.gz"}
        media = "application/vnd.oci.image.manifest.v1+json"
        manifest = {"schemaVersion": 2, "mediaType": media,
                    "artifactType": "application/vnd.evalium.worker.v1",
                    "config": blob(b"{}", "application/vnd.oci.empty.v1+json"), "layers": [layer]}
        ref = blob(encode(manifest), media)
        ref["annotations"] = {"org.opencontainers.image.ref.name": "worker"}
        (layout / "index.json").write_bytes(encode({"schemaVersion": 2, "manifests": [ref]}))
        (layout / "oci-layout").write_bytes(encode({"imageLayoutVersion": "1.0.0"}))
        layout.rename(target)
    print(ref["digest"], target.name + ":worker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--oci-layout", type=Path, help="Also write a new ORAS-compatible OCI layout")
    args = parser.parse_args()
    build(args.target)
    if args.oci_layout:
        build_layout(args.target, args.oci_layout)
