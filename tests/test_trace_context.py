"""Replay the optional base-context collector without making calls to a provider."""

import json
from types import SimpleNamespace

import pytest

from evalium.generation.tools.base_examples import BaseExamples
from evalium.generation.trace_context import SOURCE_CHARS, traced_setup_context
from evalium.generation.writer_context import draft_context
from evalium.worker.trace_access import collect


@pytest.mark.parametrize("mode", ["grounded_v3", "dynamic"])
def test_real_caller_drives_setup_and_static_fallback_is_unchanged(tmp_path, mode):
    base, head = tmp_path / "base", tmp_path / "head"
    tests = base / "tests"
    tests.mkdir(parents=True)
    head.mkdir()
    (base / "api.py").write_text("def focal(x):\n    return x\n")
    (head / "api.py").write_text("def focal(x):\n    return x + 1\n")
    (head / "tests").mkdir()
    (head / "tests/test_api.py").write_text("def test_case():\n    assert head_only\n")
    (tests / "conftest.py").write_text(
        "import pytest\n@pytest.fixture(name='value')\ndef input_fixture():\n    return 4\n"
        "@pytest.fixture\ndef unrelated_fixture():\n    return 'unused'\n"
    )
    source = (
        "import pytest\ndef adapter(value):\n    return focal(value)\n"
        "@pytest.mark.parametrize('expected', [4])\n"
        "def test_case(value, expected):\n    assert adapter(value) == expected\n"
        "def test_unrelated():\n    assert False\n"
    )
    target = tests / "test_api.py"
    target.write_text(source)
    namespace = {}
    for path in [base / "api.py", target]:
        exec(compile(path.read_text(), str(path), "exec"), namespace)

    def run(panel, *, inline):
        namespace["test_case"](4, 4)
        return {"status": "passed"}

    calls = []

    def trace(focus):
        calls.append(focus)
        return collect(run, {}, focus, [base])

    sandbox = SimpleNamespace(case=SimpleNamespace(base=base, head=head), native_panel=None, trace_access=trace)

    def obtain(**options):
        return draft_context(base, "focal(x)", "", {"api.py": [2]}, head=head,
                             access_mode=mode, sandbox=sandbox, **options)

    original = obtain()
    assert "traced_setup" not in original
    assert len(calls) == int(mode == "dynamic")
    calls.clear()
    result = obtain(traced_setup=True)
    assert len(calls) == 1
    evidence = result.pop("traced_setup")
    assert result == original
    assert evidence["status"] == "found"
    assert [f["symbol"] for f in evidence["route"]] == ["test_case", "adapter", "focal"]
    blocks = {b["kind"]: b for b in evidence["blocks"]}
    assert blocks["caller"]["source"] == "\n".join(source.splitlines()[3:6])
    assert blocks["fixture"]["path"] == "tests/conftest.py"
    assert blocks["helper"]["source"].startswith("def adapter")
    assert blocks["import"]["source"] == "import pytest"
    assert "unrelated" not in json.dumps(evidence)
    assert "head_only" not in json.dumps(evidence)


def setup(base, path="tests/test_x.py", line=4, status="found", scope="changed_base_definition"):
    route = [{"symbol": "test_api", "path": path, "line": line}, {"symbol": "focal", "path": "api.py", "line": 1}]
    return traced_setup_context(BaseExamples(base), {"status": status, "focus_scope": scope, "routes": [route]})


def test_class_setup_is_cited_and_oversized_caller_is_not_cut(tmp_path):
    (tmp_path / "tests").mkdir()
    test = tmp_path / "tests/test_x.py"
    test.write_text("class Tests:\n    def setUp(self):\n        self.x = 1\n"
                    "    def test_api(self):\n        assert focal(self.x)\n")
    evidence = setup(tmp_path)
    assert [b["kind"] for b in evidence["blocks"]] == ["caller", "setup"]
    assert setup(tmp_path, line=2)["status"] == "no_test_caller"
    assert setup(tmp_path, status="panel_failed") == {"revision": "base", "status": "panel_failed"}
    assert setup(tmp_path, scope="enclosing_base_class")["status"] == "no_exact_focal"
    test.write_text(test.read_text() + "        assert " + repr("x" * SOURCE_CHARS))
    result = setup(tmp_path)
    assert result["status"] == "caller_too_large"
    assert result["reference"]["start_line"] == 4 and "blocks" not in result


def test_traced_paths_cannot_escape_the_base_test_corpus(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    external = tmp_path / "test_private.py"
    external.write_text("def test_api():\n    assert False\n")
    (base / "test_link.py").symlink_to(external)
    (base / "app.py").write_text(external.read_text())
    for source in (external.as_posix(), "../test_private.py", "test_link.py", "app.py"):
        assert setup(base, path=source, line=1)["status"] == "no_test_caller"


def test_trace_retries_direct_caller_without_changing_p2p(tmp_path):
    from evalium.generation.trace_selection import select_traced_setup

    (tmp_path / "lib.py").write_text("def focal(x): return x")
    (tmp_path / "test_api.py").write_text(
        "def test_red_herring(): assert 'focal(2)'\ndef test_hit(): assert focal(1)\n")
    panel = {"pytest": ["test_api.py::test_red_herring"], "target": "test_api.py::test_red_herring"}
    from evalium.environments.verified import PublicTask

    task = PublicTask("demo__demo-123", "abc", "", ["lib.py"], repo="demo/demo")
    case = SimpleNamespace(base=tmp_path, head=tmp_path, patch="", instance=task)
    access = {"entries": [{"path": "lib.py", "focal": {"line": 1, "symbol": "focal"}, "possible_callers": []}]}

    def trace(focus, *, panel):
        assert panel["pytest"] == ["test_api.py::test_hit"] and focus[0]["symbol"] == "focal"
        return dict(status="found", routes=[[dict(path="test_api.py", line=2, symbol="test_hit"),
                                            dict(path="lib.py", line=1, symbol="focal")]])

    box = SimpleNamespace(case=case, native_panel=panel, trace_access=trace)
    original = dict(status="no_observed_path", focus_scope="changed_base_definition")
    result = select_traced_setup(BaseExamples(tmp_path), original, box, access)
    assert result["blocks"][0]["source"] == "def test_hit(): assert focal(1)"
    assert len(result["attempts"]) == 2 and panel["target"].endswith("red_herring")
