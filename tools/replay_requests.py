"""Replay reviewed controls for psf__requests-1142. Uses CPython 3.9 for this historical repo."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "requests-1142"
BASE = "22623bd8c265b78b161542663ee980738441c307"
ARCHIVE_URL = f"https://codeload.github.com/psf/requests/tar.gz/{BASE}"
ARCHIVE_HASH = "d15dfee1539ca385122a041c8a91f7c04785063fa7ceeed054f8465ee57cbfb6"
PATCH_HASH = "c25c1f930edaf8514d3a5f2bc5631a8e8080ecb2511c789ec171f37d14e627a6"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def observe(snapshot, test, directory):
    checkout = directory / "repo"
    shutil.copytree(snapshot, checkout)
    (checkout / "test_candidate.py").write_bytes(test)
    shutil.copyfile(FIXTURE / "observe.py", checkout / "observe.py")
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-S", "-B", "observe.py"], cwd=checkout,
            text=True, capture_output=True, timeout=30,
        )
        if proc.returncode:
            observation = {"status": "runner_error", "detail": proc.stderr}
        else:
            observation = json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        observation = {"status": "timeout"}
    except ValueError:
        observation = {"status": "runner_error", "detail": proc.stdout + proc.stderr}
    if observation.get("detail"):
        observation["detail"] = observation["detail"].replace(str(checkout.resolve()), "<snapshot>")
    observation["seconds"] = round(time.monotonic() - started, 4)
    return observation


def run(archive, workspace):
    if digest(archive.read_bytes()) != ARCHIVE_HASH:
        raise ValueError("Source archive checksum mismatch")
    patch = (FIXTURE / "production.patch").read_bytes()
    if digest(patch) != PATCH_HASH:
        raise ValueError("Production patch checksum mismatch")
    # Only the pinned, checksum-verified public source archive is extracted.
    with tarfile.open(archive) as tar:
        tar.extractall(workspace)
    base = workspace / f"requests-{BASE}"
    head = workspace / "head"
    shutil.copytree(base, head)
    subprocess.run(["git", "apply", "-"], cwd=head, input=patch, check=True)
    candidate = (FIXTURE / "test_bodyless_get.py").read_bytes()
    primed_head = workspace / "artificial_head"
    shutil.copytree(head, primed_head)
    (primed_head / "evalium_deliberately_missing_fixture.py").write_text("")
    broken = b"import evalium_deliberately_missing_fixture\n" + candidate
    controls = [
        ("known_transition", base, head, candidate, ("assertion_failure", "passed")),
        ("identical_head", head, head, candidate, ("passed", "passed")),
        ("base_import_only", base, primed_head, broken, ("load_error", "passed")),
    ]
    results = []
    for name, before, after, test, expected in controls:
        observations = []
        for attempt in range(1, 4):
            for index, (side, snapshot) in enumerate([("before", before), ("after", after)]):
                with tempfile.TemporaryDirectory(dir=workspace) as trial:
                    observation = observe(snapshot, test, Path(trial))
                observations.append(dict(observation, side=side, attempt=attempt,
                                         expected=expected[index]))
        before_status = [r["status"] for r in observations if r["side"] == "before"]
        after_passed = all(r["status"] == "passed" for r in observations if r["side"] == "after")
        results.append({
            "control": name, "candidate_sha256": digest(test),
            "matched_expected": all(r["status"] == r["expected"] for r in observations),
            "repeated_assertion_flip": after_passed and all(s == "assertion_failure" for s in before_status),
            "observations": observations,
        })
    return {
        "instance_id": "psf__requests-1142", "base_commit": BASE,
        "source_sha256": ARCHIVE_HASH, "production_patch_sha256": PATCH_HASH,
        "python": sys.version.split()[0], "author": "reviewed calibration fixture",
        "controls": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded source archive")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 9):
        parser.error("Run with CPython 3.9 for compatibility with this Requests snapshot")
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        archive = args.archive
        if archive is None:
            archive = workspace / "source.tar.gz"
            with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as source:
                archive.write_bytes(source.read())
        report = run(archive, workspace)
    print(json.dumps(report, indent=2))
    return 0 if all(c["matched_expected"] for c in report["controls"]) else 1


if __name__ == "__main__":
    sys.exit(main())
