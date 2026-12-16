"""No internet or known benchmark repositories required."""

from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from evalium import panels
from evalium.environments import artifact_worker, build_inputs
from evalium.environments.build_artifacts import _reuse_on_head
from evalium.results.comparison import _check_matching_cohorts


def _diff(name):
    return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-before\n+after\n"


def _source(tmp_path, declaration='find_namespace_packages(where="lib")', name="lib/extra/render/axis.py"):
    base = tmp_path / "base"
    (base / name).parent.mkdir(parents=True)
    (base / name).write_text("before\n")
    (base / "setup.py").write_text(
        'from setuptools import setup, find_namespace_packages, find_packages\n'
        'setup(package_dir={"": "lib"}, packages=' + declaration + ')\n')
    head = tmp_path / "head"
    shutil.copytree(base, head)
    (head / name).write_text("after\n")
    return base, head, _diff(name), "lib/core", [Path("lib/core/native.abi3.so")]


def test_namespace_sibling_reuses_only_existing_plain_python(tmp_path):
    args = _source(tmp_path)
    assert _reuse_on_head(*args)
    base, head, *_ = args
    (head / "lib/extra/render/axis.py").write_text("from cython import cfunc")
    assert not _reuse_on_head(*args)
    (head / "lib/extra/render/axis.py").unlink()
    assert not _reuse_on_head(*args)


def test_package_discovery_requires_init_for_regular_package(tmp_path):
    args = _source(tmp_path, 'find_packages("lib")')
    assert not _reuse_on_head(*args)
    for root in args[:2]:
        (root / "lib/extra/__init__.py").touch()
        (root / "lib/extra/render/__init__.py").touch()
    assert _reuse_on_head(*args)


@pytest.mark.parametrize("declaration", [
    'find_namespace_packages(where="src")', 'find_namespace_packages("lib", exclude=["extra.*"])',
    'find_namespace_packages("lib", include=["core"])', 'find_namespace_packages(variable)',
    'some_other_function("lib")', '[]', 'bad syntax',
])
def test_ambiguous_or_excluded_sibling_never_qualifies(tmp_path, declaration):
    assert not _reuse_on_head(*_source(tmp_path, declaration))


@pytest.mark.parametrize("native", ["sub/helper.pyx", "core.c", "module.pxd", "meson.build"])
def test_sibling_with_native_build_inputs_requires_rebuild(tmp_path, native):
    args = _source(tmp_path)
    path = args[0] / "lib/extra" / native
    path.parent.mkdir(exist_ok=True)
    path.touch()
    assert not _reuse_on_head(*args)


def test_mixed_patch_or_symlink_cannot_reuse(tmp_path):
    base, head, patch, package, files = _source(tmp_path)
    assert not _reuse_on_head(base, head, patch + _diff("setup.py"), package, files)
    directory = head / "lib/extra"
    directory.rename(tmp_path / "external")
    directory.symlink_to(tmp_path / "external")
    assert not _reuse_on_head(base, head, patch, package, files)


def test_verified_image_inputs_staged_by_hash(tmp_path):
    data = b"native library archive"
    checksum = sha256(data).hexdigest()
    (tmp_path / "setup.py").write_text(f'DIGEST="{checksum}"')
    copies = []

    def image_run(image, python, isolated, site, flag, script, package, arg=None, **kw):
        assert (isolated, site, flag, package) == ("-I", "-S", "-c", "core")
        if script == build_inputs._LIST:
            return subprocess.CompletedProcess([], 0, stdout=json.dumps([checksum, "0" * 64, "../untrusted"]))
        assert arg == checksum
        copies.append(arg)
        kw["stdout"].write(data)

    for i in range(3):
        if i == 2:
            (tmp_path / "build-inputs" / checksum).write_bytes(b"corrupt")
        with build_inputs.build_inputs(tmp_path, image_run, "image", "python", "lib/core", tmp_path, {}) as mounts:
            (root, target), = mounts
            assert target == "/build-inputs"
            assert (root / "cache/core" / checksum).read_bytes() == data
        assert not root.exists()
    assert copies == [checksum, checksum]


def test_corrupt_download_never_reaches_offline_build(tmp_path, monkeypatch):
    data = b"wheel contents"
    digest = sha256(data).hexdigest()
    dest = "wheels/demo-1-py3-none-any.whl"
    pin = {"url": "https://example.org/dependency.whl", "sha256": digest}
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"org/tool": {dest: pin}}))
    monkeypatch.setenv("EVALIUM_BUILD_DEPS_FILE", str(lock))
    locked = build_inputs.build_lock()["org/tool"]
    args = tmp_path, None, "image", "python", "demo", tmp_path, locked
    monkeypatch.setattr("evalium.case.urlopen", lambda *a, **kw: io.BytesIO(b"broken"))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        with build_inputs.build_inputs(*args):
            pytest.fail("bad wheel accepted")
    monkeypatch.setattr("evalium.case.urlopen", lambda *a, **kw: io.BytesIO(data))
    with build_inputs.build_inputs(*args) as mounts:
        assert (mounts[0][0] / dest).read_bytes() == data
    identity = build_inputs.lock_identity()
    lock.write_text("{}")
    with pytest.raises(ValueError, match="dependency locks"):
        _check_matching_cohorts(identity, build_inputs.lock_identity())


@pytest.mark.parametrize("dest,url", [
    ("wheels/../demo.whl", "https://example.org"),
    ("wheels/demo.whl", "file:///private"),
    ("wheels/demo.whl", "http://example.org"),
    ("wheels/demo.whl", "https://user:pass@example.org"),
    ("cache/namespace/" + "0"*64, "https://example.org"),
    ("cache/../" + "1"*64, "https://example.org"),
])
def test_untrusted_input_paths_and_urls_rejected(tmp_path, monkeypatch, dest, url):
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"repo": {dest: {"url": url, "sha256": "1"*64}}}))
    monkeypatch.setenv("EVALIUM_BUILD_DEPS_FILE", str(lock))
    with pytest.raises(ValueError):
        build_inputs.build_lock()


def test_build_deps_are_private_and_never_follow_checkout_links(tmp_path, monkeypatch):
    src, inputs, image = (tmp_path / n for n in ("src", "inputs", "image"))
    src.mkdir()
    egg = image / ".eggs/tool-1.egg"
    egg.mkdir(parents=True)
    (egg / "module.py").touch()
    (image / ".eggs/unsafe.egg").symlink_to(egg)
    (inputs / "cache/core").mkdir(parents=True)
    (inputs / "wheels").mkdir()
    wheel = inputs / "wheels/tool-1-py3-none-any.whl"
    wheel.touch()
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: commands.append(cmd))
    env, receipt = artifact_worker.prepare_dependencies(src, tmp_path, inputs, image)
    assert all(arg in commands[0] for arg in ("--isolated", "--no-index", "--no-deps", str(wheel)))
    assert env["PIP_NO_INDEX"] == "1" and env["PYTHONPATH"] == str(tmp_path / "dependencies")
    assert receipt["evalium.eggs"] == egg.name
    assert (src / ".eggs" / egg.name / "module.py").exists()
    other = tmp_path / "other"
    other.mkdir()
    (other / ".eggs").symlink_to(tmp_path / "outside")
    artifact_worker.prepare_dependencies(other, tmp_path, tmp_path / "empty", image)
    assert not (tmp_path / "outside").exists()


def test_preflight_diversifies_without_loose_keyword_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(panels, "runner", lambda _: ("demo", ["bin/test"], {}))
    monkeypatch.setitem(panels.FUNCTION_RUNNERS, "demo", {})
    (tmp_path / "test_alpha.py").write_text(
        "def test_a(): pass\ndef test_a_more(): pass\ndef test_b(): pass\n")
    (tmp_path / "test_beta.py").write_text("def test_b(): pass\n")
    row = {"repo": "demo", "patch": _diff("alpha.py"), "problem_statement": "alpha"}
    targets = [p["target"] for p in panels.proposals(row, tmp_path)]
    assert [s.split("::")[0] for s in targets] == ["test_alpha.py", "test_beta.py", "test_alpha.py"]
    assert "test_alpha.py::test_a" not in targets
    assert targets[:2] == [p["target"] for p in panels.proposals(row, tmp_path, limit=2)]


def test_preflight_prefers_exact_module_over_longer_names(tmp_path, monkeypatch):
    monkeypatch.setattr(panels, "runner", lambda _: ("pytest", ["pytest"], {}))
    for name in ("core/tests/test_value.py", "other/section/tests/test_very_long_module.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text("def test_valid(): pass\n")
    row = {"repo": "example", "patch": _diff("core/value.py") + _diff("other/section/long_module.py"),
           "problem_statement": "very long module"}
    assert panels.proposals(row, tmp_path)[0]["target"] == "core/tests/test_value.py::test_valid"


def test_replay_pins_the_passing_panel_and_native_bytes_not_the_cache():
    from types import SimpleNamespace
    from evalium.environments.evidence import environment_digest, replay_options

    options = [{"target": "test_broken"}, {"target": "test_good"}]
    artifacts = {side: {"sha256": side, "cache_hit": False} for side in ("base", "head")}
    box = SimpleNamespace(provisioning={"build_artifacts": artifacts})
    record = {"preflight_sha256": environment_digest(box, options[1])}
    artifacts["base"]["cache_hit"] = True
    assert replay_options(box, options, [record]) == options[1:]
    assert replay_options(box, options, [{}]) == options
    with pytest.raises(ValueError, match="Conflicting"):
        replay_options(box, options, [record, {}])
    with pytest.raises(ValueError, match="Cannot reproduce"):
        replay_options(box, options[:1], [record])
    artifacts["head"]["sha256"] = "different"
    with pytest.raises(ValueError, match="Cannot reproduce"):
        replay_options(box, options, [record])


def test_frozen_developer_evaluation_uses_same_fallback_panel(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from evalium import study, verified
    from evalium.environments.evidence import environment_digest

    options = [{"target": "bad"}, {"target": "good"}]
    box = SimpleNamespace(native_panel=options[0], provisioning={})

    @contextmanager
    def prepare(*a, **kw):
        yield "image", box, options

    monkeypatch.setattr(verified, "prepare_verified", prepare)
    monkeypatch.setattr(verified, "load_public", lambda *a: [{}])
    report = {"preflight_sha256": environment_digest(box, options[1])}
    with study.comparison_sandbox("PR", None, "image", True, reports=[report]) as (sandbox, native):
        assert sandbox.native_panel == native == options[1]
