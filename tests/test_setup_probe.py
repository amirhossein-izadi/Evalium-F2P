import copy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evalium.generation.tools.setup_probe import inspect_setup, plan, verify_setup
from evalium.worker.setup_probe import probe


def execute(tmp_path, source):
    path = tmp_path / "check.py"
    path.write_text(source)
    with patch.dict(sys.modules):
        sys.modules.pop("test_candidate", None)
        return probe(path)


def test_setup_runs_fixtures_without_the_behavior(tmp_path):
    marker = tmp_path / "ran"
    body = tmp_path / "body"
    result = execute(tmp_path, f"""
from pathlib import Path
import unittest
class T(unittest.TestCase):
    def setUp(self):
        Path({str(marker)!r}).touch()
    def test_example(self):
        Path({str(body)!r}).touch()
""")
    assert result == {"status": "setup_ready"}
    assert marker.exists() and not body.exists()


@pytest.mark.parametrize("where", ["setUpClass", "setUp", "tearDown"])
def test_failure_is_localized_without_sending_values(tmp_path, where):
    decorator = "@classmethod" if where == "setUpClass" else ""
    result = execute(tmp_path, f"""import unittest
class T(unittest.TestCase):
    {decorator}
    def {where}(self): raise ValueError('secret')
    def test_case(self): pass
""")
    assert result == {"status": "fixture_failed", "line": 4}


@pytest.mark.parametrize("source", ["import unittest", """import unittest
class T(unittest.TestCase):
    @unittest.skip("no environment")
    def test_case(self): pass
"""])
def test_incomplete_setup_never_reports_ready(tmp_path, source):
    assert execute(tmp_path, source) == {"status": "unverified"}


def test_missing_import_is_verified_in_both_workers_and_bound_to_source(tmp_path):
    evidence = {"kind": "relative_import", "status": "load_error"}
    source = "from .helpers import Thing\n"
    sides = []

    def observe(side, data, mode):
        assert mode == "setup_probe"
        sides.append(side)
        return {**execute(tmp_path, data.decode()), "detail": "secret"}

    report = inspect_setup(SimpleNamespace(observe=observe), source, evidence)
    assert sides == ["base", "head"]
    assert report["observed"]["head"] == {"status": "load_failed", "line": 1}
    assert "secret" not in str(report)
    verify_setup(report, source, evidence)
    for field in ("base", "head"):
        corrupt = copy.deepcopy(report)
        del corrupt["observed"][field]
        with pytest.raises(ValueError):
            verify_setup(corrupt, source, evidence)
    with pytest.raises(ValueError):
        verify_setup(report, source + "\n", evidence)
    with pytest.raises(ValueError):
        verify_setup(report, source, {"kind": "assertion"})


def test_local_bootstrap_only_omitted_from_disposable_copy(tmp_path):
    source = """import unittest
if not registry.ready:
    registry.initialize()
class T(unittest.TestCase):
    def test_case(self): raise AssertionError
"""
    evidence = {"kind": "runtime", "status": "load_error"}
    data, record = plan(source, evidence)
    assert record["omitted_guards"] == [[2, 3]]
    assert execute(tmp_path, source)["status"] == "load_failed"
    assert execute(tmp_path, data.decode()) == {"status": "setup_ready"}
    assert "raise AssertionError" in data.decode()
    assert plan(source.replace("initialize()", "initialize(); assert False"), evidence)[0] == (
        source.replace("initialize()", "initialize(); assert False").encode()
    )
    assert plan(source, {"kind": "assertion"}) is None
