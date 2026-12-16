import io
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from evalium.environments.artifact_worker import matches_revision
from evalium.environments.build_artifacts import _overlay, provision_artifacts


def _repository(root):
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "base"], check=True)
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _tar(stream, files):
    with tarfile.open(fileobj=stream, mode="w") as bundle:
        for name, content in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            bundle.addfile(entry, io.BytesIO(content))


def test_image_provenance_compares_tracked_bytes_and_link_targets(tmp_path):
    file = tmp_path / "source.py"
    file.write_text("answer = 7\n")
    (tmp_path / "source-link").symlink_to("./source.py")
    revision = _repository(tmp_path)
    file.chmod(0o755)
    (tmp_path / "compiled.so").write_bytes(b"not tracked")
    assert matches_revision(tmp_path, revision) == {Path("source.py"), Path("source-link")}
    file.write_text("answer = 8\n")
    assert matches_revision(tmp_path, revision) is None


@pytest.mark.parametrize("changed,head_source", [("api.py", "verified_image"), ("extension.pyx", "revision_build")])
def test_snapshot_reuses_or_rebuilds_artifacts_for_head(tmp_path, changed, head_source):
    base, head = tmp_path / "base", tmp_path / "head"
    (base / "sklearn").mkdir(parents=True)
    (base / "sklearn" / changed).write_text("old = 1\n")
    shutil.copytree(base, head)
    (head / "sklearn" / changed).write_text("new = 1\n")
    patch = f"diff --git a/sklearn/{changed} b/sklearn/{changed}\n--- a/sklearn/{changed}\n+++ b/sklearn/{changed}\n@@ -1 +1 @@\n-old = 1\n+new = 1\n"
    calls = []
    output = "sklearn/extension.cpython-39-x86_64-linux-gnu.so"

    def image_run(image, python, flag, script, package, revision, *, mounts, timeout, stdout, stderr):
        calls.append((revision, mounts))
        _tar(stdout, {output: b"base" if revision else b"new"})

    row = provision_artifacts(tmp_path / "cache", image_run, "image", "python", "scikit-learn/scikit-learn",
                              "base", base, head, patch)
    assert row["base"]["source"] == "verified_image"
    assert row["head"]["source"] == head_source
    assert (base / output).read_bytes() == b"base"
    if head_source == "verified_image":
        assert len(calls) == 1
        assert row["base"]["sha256"] == row["head"]["sha256"]
        assert (head / output).read_bytes() == b"base"
    else:
        assert calls[-1] == ("", ((head, "/build-source"),))
        assert row["base"]["sha256"] != row["head"]["sha256"]
        assert (head / output).read_bytes() == b"new"


def test_overlay_refuses_an_archive_entry_crossing_source_symlink(tmp_path):
    snapshot = tmp_path / "source"
    snapshot.mkdir()
    external = tmp_path / "other"
    external.mkdir()
    (snapshot / "sklearn").symlink_to(external, target_is_directory=True)
    archive = tmp_path / "objects.tar"
    with archive.open("wb") as stream:
        _tar(stream, {"sklearn/extension.so": b"binary"})
    with pytest.raises(ValueError, match="cross a symlink"):
        _overlay(archive, snapshot, "sklearn")
    assert list(external.iterdir()) == []


def test_only_explicit_build_tool_pin_can_differ_from_git_blob(tmp_path):
    file = tmp_path / "pyproject.toml"
    original = '[build-system]\nrequires = ["setuptools", "wheel"]\n'
    file.write_text(original)
    revision = _repository(tmp_path)
    pinned = original.replace("setuptools", "setuptools==68.0.0")
    file.write_text(pinned)
    assert matches_revision(tmp_path, revision) is None
    metadata = {}
    assert matches_revision(tmp_path, revision, metadata) == {Path("pyproject.toml")}
    assert metadata == {"evalium.build_pin": "setuptools==68.0.0"}
    for change in (pinned + "extra=1", pinned.replace("wheel", "other"), pinned.replace("==", ">=")):
        file.write_text(change)
        assert matches_revision(tmp_path, revision, {}) is None


def test_native_discovery_requires_explicit_scm_path_and_cython(tmp_path):
    from evalium.environments.project_config import native_package

    project = tmp_path / "pyproject.toml"
    config = ('[build-system]\nrequires=["Cython>=3"]\n'
              '[tool.setuptools_scm]\nversion_file="src/demo/_version.py"\n')
    project.write_text(config)
    package = tmp_path / "src/demo"
    package.mkdir(parents=True)
    assert native_package(tmp_path) is None
    (package / "native.pyx").touch()
    assert native_package(tmp_path) == "src/demo"
    for bad in ("../src/demo", "/src/demo", ".", "src/../demo"):
        project.write_text(config.replace("src/demo", bad))
        assert native_package(tmp_path) is None
    project.write_text(config)
    package.rename(tmp_path / "other")
    package.symlink_to(tmp_path / "other", target_is_directory=True)
    assert native_package(tmp_path) is None


def test_project_plugins_are_explicit_and_respect_config_precedence(tmp_path):
    from evalium.environments.project_config import pytest_settings

    cfg = tmp_path / "setup.cfg"
    cfg.write_text("[metadata]\nname = demo\n[options]\ntests_require = pytest-demo\n"
                   "[tool:pytest]\naddopts=--doctest-rst --unrelated\n")
    options, env = pytest_settings(tmp_path, ["-rA"], {})
    assert options == ["-p", "pytest_demo", "-p", "pytest_doctestplus.plugin", "-rA"]
    assert env == {"HYPOTHESIS_STORAGE_DIRECTORY": "/tmp/hypothesis"}
    cfg.write_text(cfg.read_text().replace("pytest-demo", "pytest-unrelated"))
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    assert pytest_settings(tmp_path, [], {}) == ([], {})
    (tmp_path / "pytest.ini").unlink()
    cfg.unlink()
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\naddopts="--doctest-rst"')
    options, env = pytest_settings(tmp_path, [], {"HYPOTHESIS_STORAGE_DIRECTORY": "/other"})
    assert options == ["-p", "pytest_doctestplus.plugin"]
    assert env["HYPOTHESIS_STORAGE_DIRECTORY"] == "/other"
