"""Registry and daemon doubles exercise pressure and replay without network access."""

import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalium import images
from evalium.case import sha
from evalium.environments import image_cache as cache


def image(n=1, **changes):
    ref = f"swebench/sweb.eval.x86_64.org_1776_repo-{n}:latest"
    digest = "sha256:" + sha(f"manifest-{n}".encode())
    values = dict(reference=ref, image_id="sha256:" + sha(ref.encode()), manifest_digest=digest,
                  source="published", action="pulled", base_image="base", environment_image="env",
                  digests=[f"{ref.removesuffix(':latest')}@{digest}"])
    return images.Image(**{**values, **changes})


def info(img):
    return {"Id": img.image_id, "RepoDigests": img.digests, "RepoTags": [img.reference]}


@pytest.fixture
def daemon(tmp_path, monkeypatch):
    monkeypatch.delenv("EVALIUM_IMAGE_MIRROR", raising=False)
    monkeypatch.setenv("EVALIUM_IMAGE_MIN_FREE_GIB", "16")
    state = SimpleNamespace(free=40 * 2**30, inventory={}, removed=[], busy=set(), calls=[],
                            directory=tmp_path / "images" / "managed")

    def docker(*args):
        state.calls.append(args)
        if args[0] == "ps":
            return "container" if args[-1].removeprefix("ancestor=") in state.busy else ""
        if args[:2] == ("manifest", "inspect"):
            assert "@sha256:" in args[-1]
            return '{"schemaVersion": 2}'
        assert args[:3] == ("image", "rm", "--no-prune")
        state.inventory.pop(args[-1])
        state.removed.append(args[-1])
        state.free += 6 * 2**30

    monkeypatch.setattr(cache, "_local_root", lambda: tmp_path)
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda path: state)
    monkeypatch.setattr(cache, "_docker", docker)
    monkeypatch.setattr(images, "inspect", state.inventory.get)

    def load(img, policy="missing"):
        with cache.image_lease(tmp_path, img.reference, img.source, policy) as register:
            state.inventory[img.image_id] = info(img)
            register(img)
        return state.directory / (sha(img.reference.encode()) + ".json")

    state.load = load
    return state


def test_pressure_trims_lru_to_high_water_and_only_adopts_own_images(daemon):
    for n in range(1, 5):
        os.utime(daemon.load(image(n)), (n, n))
    daemon.load(image(1, action="cache_hit"))
    assert not daemon.calls
    daemon.free = 13 * 2**30
    daemon.load(image(5, action="cache_hit"))
    assert daemon.removed == [image(2).image_id, image(3).image_id]
    assert not daemon.load(image(6, action="cache_hit")).exists()
    assert not daemon.load(image(7), "refresh").exists()
    assert not daemon.load(image(8, action="built", source="build")).exists()
    assert not daemon.load(image(9, manifest_digest=None)).exists()
    assert not daemon.load(image(10, mirror_reference="mirror/repo@digest")).exists()
    assert not daemon.load(image(11, reference="foreign/image:latest")).exists()


def test_cached_only_and_between_container_phases_are_protected(daemon, tmp_path):
    daemon.load(image())
    daemon.free = 2**30
    with pytest.raises(ZeroDivisionError):
        with cache.image_lease(tmp_path, image().reference, "published", "cached"):
            assert not daemon.calls
            daemon.load(image(2, action="cache_hit"))
            assert not daemon.removed
            raise ZeroDivisionError
    daemon.load(image(3))
    assert daemon.removed == [image().image_id]


@pytest.mark.parametrize("reason", ["alias", "digest", "container", "corrupt", "id", "registry", "remote", "off"])
def test_uncertain_ownership_or_recovery_skips_eviction(daemon, monkeypatch, reason):
    receipt = daemon.load(image())
    key = image().image_id
    item = daemon.inventory[key]
    if reason == "alias":
        item["RepoTags"].append("user/keep:latest")
    elif reason == "digest":
        item["RepoDigests"] = image(2).digests
    elif reason == "container":
        daemon.busy.add(key)
    elif reason == "corrupt":
        receipt.write_text(json.dumps({"reference": "foreign"}))
    elif reason == "id":
        item["Id"] = image(2).image_id
    elif reason == "registry":
        monkeypatch.setattr(cache, "_docker", Mock(side_effect=["", subprocess.TimeoutExpired("docker", 20)]))
    elif reason == "remote":
        monkeypatch.setattr(cache, "_local_root", lambda: None)
    else:
        monkeypatch.setenv("EVALIUM_IMAGE_MIN_FREE_GIB", "0")
    daemon.free = 2**30
    daemon.load(image(3))
    assert not daemon.removed and receipt.exists()


@pytest.mark.parametrize("wrong", [None, "Id", "RepoDigests"])
def test_restore_only_by_pinned_official_digest(tmp_path, monkeypatch, wrong):
    monkeypatch.delenv("EVALIUM_IMAGE_MIRROR", raising=False)
    img = image()
    spec = SimpleNamespace(instance_image_key=img.reference, base_image_key="base", env_image_key="env")
    item = info(img)
    if wrong:
        item[wrong] = info(image(2))[wrong]
    pull = Mock()
    monkeypatch.setattr(images.subprocess, "run", pull)
    monkeypatch.setattr(images, "inspect", Mock(side_effect=[None, item]))
    pin = images.ImagePin(img.image_id, img.manifest_digest)
    if wrong:
        with pytest.raises(ValueError, match="immutable image|official manifest"):
            images.resolve(tmp_path, spec, pinned=pin)
    else:
        restored = images.resolve(tmp_path, spec, pinned=pin)
        assert restored.image_id == img.image_id and restored.action == "restored_published"
    pull.assert_called_once_with(["docker", "pull", "--platform", "linux/amd64", img.digests[0]],
                                 check=True, timeout=3600)


def test_containerd_reports_digest_only_restores_in_repo_tags(daemon):
    restored = image(action="restored_published")
    daemon.load(restored)
    daemon.inventory[restored.image_id]["RepoTags"] = restored.digests
    daemon.free = 15 * 2**30
    daemon.load(image(2))
    assert daemon.removed == [restored.image_id]


def test_pull_crosses_threshold_while_current_image_is_leased(daemon, tmp_path):
    daemon.load(image(1))
    img = image(2)
    with cache.image_lease(tmp_path, img.reference, "published", "missing") as register:
        daemon.free = 10 * 2**30
        daemon.inventory[img.image_id] = info(img)
        register(img)
        assert daemon.removed == [image(1).image_id]
        assert img.image_id in daemon.inventory


def test_cli_path_holds_the_lease_until_snapshot_teardown(daemon, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from evalium.environments import verified

    img = image()
    daemon.inventory[img.image_id] = info(img)
    spec = SimpleNamespace(instance_image_key=img.reference)
    monkeypatch.setattr(verified, "recipe", lambda *args: spec)
    monkeypatch.setattr(verified, "resolve", lambda *args, **kwargs: img)

    @contextmanager
    def snapshot(*args):
        try:
            yield img
        finally:
            daemon.load(image(2, action="cache_hit"))
            assert not daemon.removed

    monkeypatch.setattr(verified, "_snapshot", snapshot)
    with verified.prepare_verified(tmp_path, {}) as prepared:
        assert prepared == img
        daemon.free = 8 * 2**30
        daemon.load(image(3, action="cache_hit"))
        assert not daemon.removed
    daemon.load(image(4, action="cache_hit"))
    assert daemon.removed == [img.image_id]


def test_do_not_use_client_disk_space_for_remote_docker(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://remote.example:2376")
    monkeypatch.setattr(cache, "_docker", Mock(side_effect=AssertionError))
    assert cache._local_root() is None
