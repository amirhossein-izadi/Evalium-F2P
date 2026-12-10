"""Fail closed when the Verified dependency or mirror image is untrusted."""

import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalium import images, verified
from evalium.environments import swebench

REFERENCE = "swebench/sweb.eval.x86_64.fixture-1:latest"
DIGEST = "sha256:" + "a" * 64
MIRRORED = f"mirror.example.org/cache/{REFERENCE.removesuffix(':latest')}@{DIGEST}"
UPSTREAM = f"docker.io/{REFERENCE.removesuffix(':latest')}@{DIGEST}"
IMAGE_ID = "sha256:" + "b" * 64
SPEC = SimpleNamespace(instance_image_key=REFERENCE, base_image_key="base:x", env_image_key="env:y")


@pytest.fixture
def digest_lock(monkeypatch, tmp_path):
    lock = tmp_path / "digests.json"
    lock.write_text(json.dumps({REFERENCE: DIGEST}))
    monkeypatch.setenv("EVALIUM_IMAGE_MIRROR", "mirror.example.org/cache")
    monkeypatch.setenv("EVALIUM_IMAGE_DIGESTS_FILE", str(lock))
    return lock


def test_mirror_pulls_an_immutable_ref_and_records_provenance(monkeypatch, digest_lock):
    item = {"Id": IMAGE_ID, "RepoDigests": [MIRRORED]}
    # A mutable upstream cache entry with an unrelated digest must not win.
    inspect = Mock(side_effect=[None, {"Id": "stale", "RepoDigests": ["other@bad"]}, item])
    pull = Mock()
    monkeypatch.setattr(images, "inspect", inspect)
    monkeypatch.setattr(images.subprocess, "run", pull)
    result = images.resolve(digest_lock.parent, SPEC)
    assert (result.reference, result.image_id, result.action) == (REFERENCE, IMAGE_ID, "pulled_mirror")
    assert (result.mirror_reference, result.manifest_digest) == (MIRRORED, DIGEST)
    assert [args.args[0] for args in inspect.call_args_list] == [MIRRORED, REFERENCE, MIRRORED]
    pull.assert_called_once_with(["docker", "pull", "--platform", "linux/amd64", MIRRORED], check=True, timeout=3600)


@pytest.mark.parametrize("permitted", [True, False])
def test_cached_policy_checks_the_upstream_digest_without_pulling(monkeypatch, digest_lock, permitted):
    monkeypatch.setattr(images, "inspect", Mock(side_effect=[
        None, {"Id": IMAGE_ID, "RepoDigests": [UPSTREAM if permitted else f"unrelated.example.org/repo@{DIGEST}"]},
    ]))
    pull = Mock()
    monkeypatch.setattr(images.subprocess, "run", pull)
    if permitted:
        assert images.resolve(digest_lock.parent, SPEC, policy="cached").action == "cache_hit"
    else:
        with pytest.raises(ValueError, match="cached image unavailable with trusted digest"):
            images.resolve(digest_lock.parent, SPEC, policy="cached")
    pull.assert_not_called()


@pytest.mark.parametrize("policy", ["missing", "refresh"])
def test_mirror_digest_mismatch_never_falls_back_to_upstream_pull(monkeypatch, digest_lock, policy):
    bad = {"Id": IMAGE_ID, "RepoDigests": [MIRRORED.replace(DIGEST, IMAGE_ID)]}
    monkeypatch.setattr(images, "inspect", Mock(side_effect=[bad] if policy == "refresh" else [None, None, bad]))
    pull = Mock()
    monkeypatch.setattr(images.subprocess, "run", pull)
    with pytest.raises(ValueError, match="Pulled mirror image lacks the expected manifest digest"):
        images.resolve(digest_lock.parent, SPEC, policy=policy)
    assert [args.args[0][-1] for args in pull.call_args_list] == [MIRRORED]


def test_mirror_configuration_requires_a_trusted_digest_but_keeps_prior_id_pins(monkeypatch, digest_lock):
    digest_lock.write_text("{}")
    inspect = Mock(return_value={"Id": IMAGE_ID})
    monkeypatch.setattr(images, "inspect", inspect)
    with pytest.raises(ValueError, match="trusted sha256 manifest digest"):
        images.resolve(digest_lock.parent, SPEC)
    inspect.assert_not_called()
    assert images.resolve(digest_lock.parent, SPEC, pinned=IMAGE_ID).image_id == IMAGE_ID
    inspect.assert_called_once_with(IMAGE_ID)


def test_mirror_pull_error_does_not_try_a_mutable_tag(monkeypatch, digest_lock):
    monkeypatch.setattr(images, "inspect", Mock(return_value=None))
    pull = Mock(side_effect=subprocess.CalledProcessError(23, ["docker", "pull"]))
    monkeypatch.setattr(images.subprocess, "run", pull)
    with pytest.raises(ValueError, match=r"Mirror pull failed.*Docker exit 23"):
        images.resolve(digest_lock.parent, SPEC)
    assert [args.args[0][-1] for args in pull.call_args_list] == [MIRRORED]


@pytest.mark.parametrize("wrong_id", [False, True])
def test_evicted_pin_uses_original_digest_even_when_the_lock_has_changed(monkeypatch, digest_lock, wrong_id):
    digest_lock.write_text(json.dumps({REFERENCE: IMAGE_ID}))
    inspect = Mock(side_effect=[None, {"Id": DIGEST if wrong_id else IMAGE_ID, "RepoDigests": [MIRRORED]}])
    pull = Mock()
    monkeypatch.setattr(images, "inspect", inspect)
    monkeypatch.setattr(images.subprocess, "run", pull)
    pin = images.ImagePin(IMAGE_ID, DIGEST)
    if wrong_id:
        with pytest.raises(ValueError, match="Expected immutable image"):
            images.resolve(digest_lock.parent, SPEC, pinned=pin)
    else:
        result = images.resolve(digest_lock.parent, SPEC, pinned=pin)
        assert (result.image_id, result.manifest_digest, result.action) == (IMAGE_ID, DIGEST, "restored_mirror")
    assert [args.args[0] for args in inspect.call_args_list] == [IMAGE_ID, MIRRORED]
    pull.assert_called_once_with(["docker", "pull", "--platform", "linux/amd64", MIRRORED], check=True, timeout=3600)


def test_cache_only_pin_never_pulls(monkeypatch, digest_lock):
    monkeypatch.setattr(images, "inspect", Mock(return_value=None))
    pull = Mock()
    monkeypatch.setattr(images.subprocess, "run", pull)
    with pytest.raises(ValueError, match="Required cached image unavailable"):
        images.resolve(digest_lock.parent, SPEC, policy="cached", pinned=images.ImagePin(IMAGE_ID, DIGEST))
    pull.assert_not_called()


def test_published_image_records_the_upstream_manifest_digest(monkeypatch, tmp_path):
    monkeypatch.delenv("EVALIUM_IMAGE_MIRROR", raising=False)
    monkeypatch.setattr(images, "inspect", Mock(return_value={"Id": IMAGE_ID, "RepoDigests": [UPSTREAM, MIRRORED]}))
    assert images.resolve(tmp_path, SPEC).manifest_digest == DIGEST


def test_wrong_swebench_version_stops_verified_before_dataset_or_docker(monkeypatch, tmp_path):
    monkeypatch.setattr(swebench, "version", lambda _: "5.0.0")
    load = Mock()
    monkeypatch.setattr(verified, "load_public", load)
    with pytest.raises(swebench.IncompatibleSWEBench, match=r"version 5.0.0.*requires 4.1.0.*uv sync --locked"):
        verified.verified(SimpleNamespace(instances=["fixture-1"]), tmp_path / "out")
    load.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_pinned_version_with_missing_interface_has_an_actionable_error(monkeypatch):
    monkeypatch.setattr(swebench, "version", lambda _: "4.1.0")
    monkeypatch.setattr(swebench, "import_module", Mock(return_value=SimpleNamespace()))
    with pytest.raises(swebench.IncompatibleSWEBench, match=r"missing .*MAP_REPO_VERSION_TO_SPECS.*uv sync --locked"):
        swebench.require_swebench()


def test_official_cli_reports_incompatibility_without_a_traceback(monkeypatch, capsys):
    from evalium.cli import main

    monkeypatch.setattr(swebench, "version", lambda _: "5.0.0")
    monkeypatch.setattr("sys.argv", ["evalium", "--output", "unused", "verified", "fixture-1"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2
    stderr = capsys.readouterr().err
    assert "Evalium requires 4.1.0" in stderr
    assert "Traceback" not in stderr
