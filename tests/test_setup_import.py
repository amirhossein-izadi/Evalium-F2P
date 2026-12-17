"""Screen and audit the exact same setup edit, without granting a writer turn."""
from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest

from evalium.case import sha
from evalium.generation.repair_loop import repair_loop, final_guidance
from evalium.generation.setup_import import proposal, available
from evalium.generation.tools.submission import CandidateReviewer
from evalium.leakage.repair_loop import verify_iterations

SOURCE = """import kit
from kit.conf import settings
if not kit.registry.ready:
    kit.setup()
import unittest
class Test(unittest.TestCase):
    def test_result(self):
        self.assertEqual(kit.result(), 2)
"""


def observation(source=SOURCE):
    line = source.splitlines().index('if not kit.registry.ready:') + 1
    return dict(status="load_error", exception="AttributeError", failure_fingerprint="a" * 64,
                detail=f'  File "/candidate.py", line {line}, in <module>\n'
                       "AttributeError: module 'kit' has no attribute 'registry'")


def make_row(tmp_path, source=SOURCE):
    (tmp_path / "candidate-1.py").write_text(source)
    return dict(artifact="candidate-1.py", behavioral_candidate=False, sha256=sha(source.encode()),
                behavior="Check the public calculation", observations=[
                    dict(observation(source), revision=r) for r in ("base", "head") * 2])


@pytest.mark.parametrize("prefix", ["kit = object()", "import kit.registry", "from another import kit",
                                    "from plugin import *", "kit.registry = None", "del kit",
                                    "def kit(): pass"])
def test_only_unambiguous_import(tmp_path, prefix):
    assert not proposal(tmp_path, make_row(tmp_path, SOURCE.replace("from kit", prefix+"\nfrom kit")))


@pytest.mark.parametrize("field,value", [("revision", "head"), ("status", "error"),
                                          ("failure_fingerprint", "b"*64), ("detail", "irrelevant")])
def test_rejects_conflicting_evidence(tmp_path, field, value):
    row = make_row(tmp_path)
    row["observations"][0][field] = value
    assert not proposal(tmp_path, row)


def package(tmp_path):
    case = SimpleNamespace(base=tmp_path/"base", head=tmp_path/"head")
    for root in (case.base, case.head):
        (root/"kit").mkdir(parents=True)
        (root/"kit"/"__init__.py").touch()
        (root/"kit"/"registry.py").touch()
    return case


def test_requires_real_module_on_both_sides(tmp_path):
    case = package(tmp_path)
    assert available(case, "kit.registry")
    child = case.base/"kit"/"registry.py"
    child.unlink()
    assert not available(case, "kit.registry")
    child.symlink_to(case.head/"kit"/"registry.py")
    assert not available(case, "kit.registry")


def test_exact_edit_is_screened_even_when_budget_spent_and_cannot_be_forged(tmp_path):
    row = make_row(tmp_path)
    box = Mock(case=package(tmp_path))
    box.verify.return_value = dict(behavioral_candidate=True, observations=[])
    reviewer = CandidateReviewer(box, tmp_path, False)
    reviewer.feedback = lambda x: {}
    reviewer.attempts.append(row)
    chat = SimpleNamespace(agent=SimpleNamespace(llm=SimpleNamespace(_dispatches=[{}], _call_limit=1)))
    anchor, _ = repair_loop(chat, reviewer, row, mechanical=False, prerequisites=False,
                            api_contracts=False, progress=True)
    fixed = SOURCE.replace("if not kit", "import kit.registry\nif not kit").encode()
    box.verify.assert_called_once_with(fixed, repeats=2)
    record = json.loads((tmp_path/"draft-quality.json").read_bytes())
    assert record["extra_dispatches"] == 0 and record["stop"] == "behavioral"
    args = (record, reviewer.attempts, row, dict(dispatch_limit=1, dispatch_count=1, sdk_turns=[{}]), 1, {"id":[]})
    assert verify_iterations(*args, progress=True, prerequisites=False, stage=tmp_path) is anchor
    record["setup_import"]["line"] += 1
    with pytest.raises(ValueError, match="mechanical setup"):
        verify_iterations(*args, progress=True, prerequisites=False, stage=tmp_path)


def test_real_last_call_only():
    error = dict(kind="attribution", revision="base", exception="TypeError")
    assert not final_guidance(error, 2)
    assert final_guidance(error, 1) == "last_attribution"
    assert final_guidance(dict(kind="call_contract", status="load_error", revision="head"),1) == "last_setup"
    assert not final_guidance(dict(kind="passes_both"),1)
