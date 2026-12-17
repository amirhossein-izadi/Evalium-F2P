import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.failure_paths import failure_fingerprint
from evalium.generation.draft_quality import missing_unittest, route_evidence
from evalium.leakage.inventory import _draft_quality_errors
from evalium.provider import Provider

BODY = "class Check(unittest.TestCase):\n    def test_result(self):\n        self.assertEqual(1, 1)\n"


def test_repr_addresses_preserve_aliases_and_non_address_content():
    digest = failure_fingerprint
    a, b = "0x7fabfd5fb1c8", "0x7d9014abc1c8"
    for kind in ("memory", "pkg.Item object"):
        x, y = (f"<{kind} at {address}>" for address in (a, b))
        assert digest(f"b'{x}' != b'value'") == digest(f"b'{y}' != b'value'")
        assert digest(x + x) != digest(x + y)
        assert digest(x + " 42") != digest(y + " 43")
        assert digest(x) != digest(x.replace(a, "<addr-0>"))
    assert digest(a) != digest(b)
    assert digest(f"<result at {a}>") != digest(f"<result at {b}>")
    assert digest("<memory at 0x123>") != digest("<memory at 0x456>")
    assert digest(f"<pkg.X object at {a}>") != digest(f"<pkg.Y object at {b}>")


def errors(line=1):
    return [dict(status="load_error", revision=side, exception="NameError",
                 detail=f'  File "/candidate.py", line {line}, in <module>\n' + "NameError: name 'unittest' is not defined\n")
            for _ in range(2) for side in ("base", "head")]


def test_repair_retains_future_docstring_decorators_and_assertion():
    prefix = '"""Docstring."""\nfrom __future__ import annotations\n'
    body = "@decorate\n" + BODY
    assert missing_unittest(prefix + body, errors(4)) == prefix + "import unittest\n" + body


@pytest.mark.parametrize("prefix", ["unittest = other\n", "import toolkit as unittest\n", "from lib import *\n",
                                    "import unittest\n", "class unittest: pass\n", "broken(\n"])
def test_dont_guess_imports(prefix):
    assert missing_unittest(prefix + BODY, errors(2)) is None


def test_import_needs_matching_evidence_and_framework_base():
    assert missing_unittest(BODY.replace("unittest.", "other."), errors()) is None
    assert missing_unittest(BODY, errors()[:2]) is None
    assert missing_unittest(BODY, errors(5)) is None
    rows = errors()
    rows[-1]["detail"] = "NameError: name 'other' is not defined"
    assert missing_unittest(BODY, rows) is None


def observed(hit=()):
    return dict(test="t", status="passed", revision="head", test_body_coverage_measured=True,
                test_body_changed_lines={"api.py": {"eligible": [3], "hit": list(hit)}},
                test_body_entries={"api.py": [2]})


def test_route_does_not_conflate_unstable_or_unmeasured_with_miss():
    def status(*heads):
        return route_evidence(None, {"observations": heads})["status"]

    assert status(observed()) == "unmeasured"
    assert status(observed(), dict(observed(), test_body_coverage_measured=False)) == "unmeasured"
    assert status(observed(), observed([3])) == "inconsistent"
    assert status(observed([3]), observed([3])) == "hit"
    assert status(*[dict(observed(), test_body_changed_lines={})] * 2) == "no_executable_target"


@pytest.mark.parametrize("mode,limit,action,expected", [
    ("retry", 2, "retry_route", "corrected"),
    ("retry", 1, "budget_exhausted", "original"),
    ("broken", 2, "retry_route", "original"),
    ("duplicate", 2, "retry_route", "original"),
    ("import", 2, "import_unittest", "import unittest\n" + BODY),
    ("valid", 2, "keep", "original"),
])
def test_shared_draft_recovery_and_provenance(tmp_path, mode, limit, action, expected):
    candidate = BODY if mode == "import" else "original"
    base, head = tmp_path / "base", tmp_path / "head"
    for directory in (base, head):
        directory.mkdir()
        (directory / "api.py").write_text("class Buffer:\n    def update(self):\n        return 1\n")
    issued = []

    def respond(**request):
        messages = str(request["messages"])
        tools = {t["function"]["name"] for t in request["tools"]}
        if tools == {"submit_test"}:
            if "Your test passed on both revisions" in messages:
                assert "Buffer.update" in messages and "entry_observed" in messages
                source = candidate if mode == "duplicate" else "corrected"
            else:
                source = candidate
        else:
            source = "revision"
        args = {"source": source, "behavior": "Check the result"}
        call = dict(id=f"t{len(issued)}", type="function", function=dict(name="submit_test", arguments=json.dumps(args)))
        issued.append(source)
        message = dict(role="assistant", content=None, tool_calls=[call])
        return ModelResponse(id="test", choices=[dict(message=message, finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=10, completion_tokens=5))

    def verify(data, repeats):
        assert repeats == 2
        if data == BODY.encode():
            return dict(behavioral_candidate=False, stable_flip=False, observations=errors())
        valid = mode == "valid" or data != candidate.encode() and mode != "broken"
        obs = []
        for _ in range(repeats):
            obs.append(dict(revision="base", test="t", status="assertion_failure" if valid else "passed"))
            obs.append(observed([3] if valid else []))
        return dict(behavioral_candidate=valid, stable_flip=valid, observations=obs)

    task = SimpleNamespace(issue="Update a public buffer.", context=[])
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head, instance=task, patch="public"),
                          changed={"api.py": [3]}, verify=verify)
    arms = ("baseline", "guided")
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path,
                      arms=arms, refinement_protocol="matched", direct_draft=True, dispatch_limit=2,
                      draft_dispatch_limit=limit, writer_interventions=["draft_quality"])
    path = tmp_path / "draft/draft-quality.json"
    ledger = json.loads(path.read_bytes())
    assert ledger["action"] == action
    assert ledger["extra_dispatches"] == int(action == "retry_route")
    assert ledger["draft_dispatches"] == 1
    if mode == "duplicate":
        assert len(ledger["attempts"]) == 1
    for arm in arms:
        assert (tmp_path / arm / "candidate-1.py").read_text() == expected
        assert (tmp_path / arm / "candidate-2.py").read_text() == "revision"
    assert not _draft_quality_errors(tmp_path, arms, limit)
    path.write_text(json.dumps(dict(ledger, extra_dispatches=2)))
    assert _draft_quality_errors(tmp_path, arms, limit)


def test_draft_quality_cannot_stack_two_repair_policies():
    with pytest.raises(ValueError):
        generation_arms(judge=True, refinement_protocol="repair_probe", writer_interventions=["draft_quality"])


def test_missed_method_has_base_package_binding_and_body_entry_evidence(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    for root in (base, head):
        (root / "lib").mkdir(parents=True)
        (root / "lib/api.py").write_text("class Concrete:\n    def run(self):\n        return 1\n")
    (base / "lib/__init__.py").write_text(
        "from .api import Concrete as _Impl\nPublic = _Impl\nOther = _Impl\nOther = 1\n")
    (head / "lib/__init__.py").write_text("from .api import Concrete as FutureOnly\n")
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head), changed={"lib/api.py": [3]})
    heads = [dict(observed(), test_body_changed_lines={"lib/api.py": {"eligible": [3], "hit": []}},
                  test_body_entries={"lib/api.py": [2]}) for _ in range(2)]
    evidence = route_evidence(box, {"observations": heads})
    assert evidence["status"] == "miss"
    target, = evidence["targets"]
    assert target["entry_observed"] == [True, True]
    assert target["symbol"] == "Concrete.run"
    assert target["base_package_bindings"] == [
        {"name": "lib.Public", "line": 2, "base_path": "lib/__init__.py"}]
