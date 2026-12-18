"""Progress is a repair input, not a behavioral verdict."""

import json
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.case import Case, Instance, INSTANCE, sha
from evalium.generation.repair_progress import checkpoint
from evalium.generation.prompts import prompt_manifest
from evalium.leakage.inventory import _draft_quality_errors
from evalium.provider import Provider
from evalium.sandbox import Sandbox


def example(name, hits=(), eligible=(1, 2)):
    return dict(sha256=sha(name.encode()), stable_flip=False, behavioral_candidate=False,
                observations=[dict(status="passed", revision=side, test="t",
                                   test_body_coverage_measured=True,
                                   test_body_changed_lines={"lib.py": {"eligible": eligible, "hit": hits}})
                              for side in ("base", "head") for _ in range(2)])


def test_only_strict_measured_improvement_replaces_working_setup():
    a = example("one", (1,))
    assert checkpoint(a, example("two", (2,))) is a
    assert checkpoint(a, example("changed denominator", (1, 2), (1, 2, 3))) is a
    better = example("superset", (1, 2))
    assert checkpoint(a, better) is better
    better["observations"][-1]["test_body_coverage_measured"] = False
    assert checkpoint(a, better) is a
    assert checkpoint({**a, "stable_flip": True}, better)["stable_flip"]
    better["behavioral_candidate"] = True
    assert checkpoint(a, better) is better
    assert checkpoint(better, a) is better


DUMMY = """import unittest
class T(unittest.TestCase):
    def test_probe(self):
        self.assertTrue(True)
"""


def test_only_inert_scaffolds_are_rejected():
    from evalium.generation.repair_progress import trivial_submission

    assert trivial_submission("placeholder")
    assert trivial_submission(DUMMY)
    assert trivial_submission(DUMMY + 'if __name__ == "__main__": unittest.main()')
    assert trivial_submission(DUMMY.replace("self.assertTrue(True)", "self.assertEqual(1, 1)"))
    for change in ("self.assertEqual(1, 2)", "self.assertTrue(fn())", "fn(); assert True",
                   "self.assertEqual(fn(), fn())", "with self.assertRaises(ValueError): fn()"):
        assert not trivial_submission(DUMMY.replace("self.assertTrue(True)", change))
    assert not trivial_submission("import project\n" + DUMMY)
    assert not trivial_submission(DUMMY.replace("    def test", "    def setUp(self): fn()\n    def test"))
    assert not trivial_submission("def invalid(")


def test_progress_is_a_separate_registered_policy():
    with pytest.raises(ValueError, match="requires iterative"):
        generation_arms(writer_interventions=["progress_repair"], refinement_protocol="matched")
    flags = ["draft_quality", "failure_repair", "iterative_repair"]
    original = prompt_manifest("testing", "matched", writer_interventions=flags)
    new = prompt_manifest("testing", "matched", writer_interventions=flags + ["progress_repair"])
    assert "repair_progress_sha256" not in original and new["repair_progress_sha256"]
    assert "repair_progress.toml" in new["asset_sha256"]


@pytest.mark.parametrize("limit,timeout,probe", [
    (3, False, False), (4, False, False), (4, True, False),
    (5, False, False), (6, False, False), (4, False, True),
])
def test_checkpoint_survives_regression_and_is_bound_to_both_forks(tmp_path, limit, timeout, probe):
    run_checkpoint(tmp_path, limit, timeout, probe)


@pytest.mark.parametrize("limit", [4, 5])
def test_rejected_placeholder_is_charged_and_next_attempt_uses_real_parent(tmp_path, limit):
    run_checkpoint(tmp_path, limit, False, False, trivial=True)


@pytest.mark.parametrize("limit", [4, 5])
@pytest.mark.parametrize("reason", ["short", "json"])
def test_invalid_submission_consumes_one_opportunity_and_restores_checkpoint(tmp_path, limit, reason):
    run_checkpoint(tmp_path, limit, False, False, invalid=reason)


def test_branch_control_survives_restore_and_reconciles_both_forks(tmp_path):
    run_checkpoint(tmp_path, 5, False, False, invalid="short", branch=True)


def test_checkpoint_survives_service_unavailable_and_requires_event(tmp_path):
    run_checkpoint(tmp_path, 4, False, False, unavailable=True)


def run_checkpoint(tmp_path, limit, timeout, probe, trivial=False, invalid=False, branch=False, unavailable=False):
    from litellm import ServiceUnavailableError, Timeout

    case = Case(Instance.load(INSTANCE), tmp_path, tmp_path, tmp_path, "")
    if branch:
        from dataclasses import replace
        case = replace(case, instance=replace(case.instance, issue="Respect disabled notifications"),
                       patch="--- a/lib.py\n+++ b/lib.py\n@@ -6,0 +7,1 @@\n+if notifications:\n")
    with patch("subprocess.check_output", return_value="image"):
        box = Sandbox(case, "image")
    flags = ["draft_quality", "failure_repair", "iterative_repair", "progress_repair"]
    if probe:
        flags.append("setup_probe")
        box.observe = lambda side, source, mode: {"status": "setup_ready", "detail": "secret value"}
    submissions = ["initial", "working_setup", "broken_again", "behavioral"]
    if limit in (5, 6):
        submissions = ["initial", "working_setup", "broken_again", "broken_again",
                       "behavioral" if limit == 5 else "broken_again"]
    if trivial:
        submissions = ["initial", "working_setup", "broken_again", DUMMY, "behavioral"]
    if invalid:
        flags.extend(["observable_repair", "joint_repair", "adaptive_joint_repair"])
        submissions = ["initial", "working_setup", "broken_again", "invalid", "behavioral"]
    if branch:
        flags.append("branch_repair")
    sent = []

    def respond(**kw):
        draft = {tool["function"]["name"] for tool in kw["tools"]} == {"submit_test"}
        code = submissions[len(sent)] if draft else "revision"
        if draft and len(sent) == 4:
            last = str(kw["messages"][-1])
            if invalid:
                assert "rejected before execution" in last and "behavior" in last
            elif trivial:
                assert "retry_trivial" not in last and "remaining" not in last
            else:
                assert "byte-identical" in last
        if code == "behavioral":
            last = str(kw["messages"][-1])
            assert "working_setup" in last and "discarded edit" in last
            assert "secret value" not in last
            if unavailable:
                raise ServiceUnavailableError(message="upstream unavailable", model="gpt-4o-mini", llm_provider="openai")
            if timeout:
                raise Timeout(message="timeout", model="gpt-4o-mini", llm_provider="openai")
        if draft:
            sent.append(code)
        args = json.dumps(dict(source=code, behavior="probe" if code == "invalid" else "exercise public behavior"))
        if code == "invalid" and invalid == "json":
            args = '{"source": "unterminated'
        action = dict(id=f"c{len(sent)}", type="function", function=dict(name="submit_test", arguments=args))
        msg = dict(role="assistant", content=None, tool_calls=[action])
        return ModelResponse(id="fixture", choices=[dict(message=msg, finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=40, completion_tokens=10))

    def verify(data, repeats):
        assert data not in (b"invalid", DUMMY.encode())
        result = example(data.decode(), eligible=())
        if branch:
            arcs = [[7, 8], [7, 10]]
            for obs in result["observations"]:
                hits = arcs if data == b"behavioral" else arcs[:1]
                obs["test_body_changed_branches"] = {"lib.py": {"eligible": arcs, "hit": hits}}
        if data == b"behavioral":
            result.update(behavioral_candidate=True, stable_flip=True)
        if data != b"working_setup":
            for obs in result["observations"]:
                if data == b"behavioral" and obs["revision"] == "head":
                    continue
                obs.update(status="error", exception="AttributeError", failure_fingerprint="bad",
                           detail="secret value")
        return result

    box.verify = verify
    arms = ("baseline", "guided")
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path, arms=arms,
                      refinement_protocol="matched", direct_draft=True, dispatch_limit=2,
                      draft_dispatch_limit=limit, writer_interventions=flags)
    ledger = tmp_path / "draft/draft-quality.json"
    record = json.loads(ledger.read_bytes())
    assert record["extra_dispatches"] == min(limit - 1, 4)
    if invalid:
        bad = record["steps"][2]["invalid_submission"]
        if invalid == "json":
            assert bad["malformed_json"] and bad["fields"] == []
        else:
            assert bad["fields"] == ["behavior"]
        assert len(record["attempts"]) == limit - 1
        assert record["stop"] == ("behavioral" if limit == 5 else "budget_exhausted")
        if limit == 5:
            assert record["steps"][3]["retry_invalid"] == bad
        options = dict(iterative=True, progress=True, observable_repair=True, joint_repair=True, adaptive_joint_repair=True)
        if branch:
            options["branch_repair"] = True
            original = ledger.read_bytes()
            for step in record["steps"][1:3]:
                assert step["joint_mode"] == "opposite"
                assert step["branch_control"]["source"] == sha(b"working_setup")
                assert step["branch_result"] == "both"
            assert "branch_control" not in record["steps"][3]
            record["steps"][1]["branch_result"] = "lost"
            ledger.write_text(json.dumps(record))
            errors = _draft_quality_errors(tmp_path, arms, limit, **options)
            assert "inconsistent iterative repair" in errors[0]
            record["steps"][1]["branch_result"] = "both"
            ledger.write_bytes(original)
        if limit == 5:
            assert record["steps"][3]["joint_mode"] == "resubmit"
            original = ledger.read_bytes()
            record["steps"][3]["joint_mode"] = "none"
            ledger.write_text(json.dumps(record))
            errors = _draft_quality_errors(tmp_path, arms, limit, **options)
            assert "inconsistent iterative repair" in errors[0]
            record["steps"][3]["joint_mode"] = "resubmit"
            ledger.write_bytes(original)
        assert not _draft_quality_errors(tmp_path, arms, limit, **options)
        bad["arguments_sha256"] = sha(b"fake")
        ledger.write_text(json.dumps(record))
        assert _draft_quality_errors(tmp_path, arms, limit, **options)
        return
    if trivial:
        if limit == 5:
            assert record["steps"][2]["prompt_sha256"] == record["steps"][3]["prompt_sha256"]
        assert record["steps"][2]["trivial"] == sha(DUMMY.encode())
        assert len(record["attempts"]) == limit - 1
        assert record["stop"] == ("behavioral" if limit == 5 else "budget_exhausted")
        assert record["anchor_sha256"] == sha(b"behavioral" if limit == 5 else b"working_setup")
        assert not _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True)
        record["steps"][2]["trivial"] = sha(b"fake")
        ledger.write_text(json.dumps(record))
        assert _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True)
        return
    if limit in (5, 6):
        assert record["steps"][2]["duplicate"] == sha(b"broken_again")
        assert record["attempts"].count(sha(b"broken_again")) == 1
    if limit == 6:
        assert record["stop"] == "no_new_submission"
    if timeout or unavailable:
        assert record["stop"] == ("provider_unavailable" if unavailable else "model_timeout")
        from evalium.generation.diagnostics import stage_failures
        result = stage_failures(tmp_path, ["draft"])["draft"]
        assert result["category"] == ("provider_unavailable" if unavailable else "provider_timeout")
        assert result["usage_complete"] is False
    expected = "behavioral" if limit in (4, 5) and not (timeout or unavailable) else "working_setup"
    for arm in arms:
        assert (tmp_path / arm / "candidate-1.py").read_text() == expected
    assert not _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True, setup_probe=probe)
    if unavailable:
        usage_path = tmp_path / "draft/usage.json"
        usage = json.loads(usage_path.read_bytes())
        assert usage["dispatch_count"] == 4 and record["steps"][-1]["output"] is None
        usage["sdk_turns"][-1]["last_conversation_error"]["event_id"] = "unrelated"
        usage_path.write_text(json.dumps(usage))
        assert _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True)
        return
    if probe:
        assert _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True)
        assert "setup_probe" not in record["steps"][-1]  # repairing from a restored checkpoint
        del record["steps"][0]["setup_probe"]["observed"]["head"]
        ledger.write_text(json.dumps(record))
        assert _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True, setup_probe=True)
        return
    assert _draft_quality_errors(tmp_path, arms, limit, iterative=True)
    record["steps"][-1]["progress"]["runnable"] = sha(b"fake")
    ledger.write_text(json.dumps(record))
    assert _draft_quality_errors(tmp_path, arms, limit, iterative=True, progress=True)


def test_attribute_evidence_must_be_shared_and_match_the_writer_statement():
    from evalium.generation.repair_progress import blocked_access

    code = b"try:\n    run()\nfinally:\n    app.cleanup()\n"
    row = example(code.decode())
    for obs in row["observations"]:
        obs.update(status="error", exception="AttributeError", test_line=4,
                   detail="hidden value\nAttributeError: 'PrivateName' object has no attribute 'cleanup'")
    assert blocked_access(row, code) == {"line": 4, "access": "app.cleanup", "in_finally": True}
    row["observations"][0]["test_line"] = 2
    assert blocked_access(row, code) is None
    for obs in row["observations"]:
        obs["test_line"] = 2
    assert blocked_access(row, code) is None
    with pytest.raises(ValueError, match="digest"):
        blocked_access(row, b"another test")


PREVIOUS = """def test_resource(self):
    try:
        self.assertTrue(helper())
    finally:
        release()
"""
BROKEN = """def test_resource(self):
    try:
        self.assertTrue(use_resource())
    finally:
        client.cleanup()
        release()
"""


def broken_cleanup(code):
    row = example(code)
    for obs in row["observations"]:
        obs.update(status="error", exception="AttributeError", test_line=5, failure_fingerprint="missing",
                   detail='  File "/candidate.py", line 5, in test_resource\n    client.cleanup()\n'
                          "AttributeError: 'Resource' object has no attribute 'cleanup'")
    return row


def test_teardown_requires_unchanged_remainder_and_an_independent_check():
    from evalium.generation.teardown import restore_finally

    def restore(code, previous=PREVIOUS):
        return restore_finally(previous.encode(), code.encode(), broken_cleanup(code))
    assert restore(BROKEN) == BROKEN.replace("        client.cleanup()\n", "").encode()
    assert restore(BROKEN.replace("release()", "unrelated()")) is None
    assert restore(BROKEN.replace("client.cleanup()", "client.cleanup(); self.assertTrue(False)")) is None
    assert restore(BROKEN.replace("self.assertTrue(use_resource())", "use_resource()")) is None
    assert restore(BROKEN, BROKEN) is None
    assert restore(BROKEN.replace("client.cleanup()", "client.cleanup(flag)")) is None
    assert restore(BROKEN.replace("finally:", "except Exception:")) is None


@pytest.mark.parametrize("success", [True, False])
def test_teardown_is_charged_as_a_screening_and_replayed_in_audit(tmp_path, success):
    case = Case(Instance.load(INSTANCE), tmp_path, tmp_path, tmp_path, "")
    with patch("subprocess.check_output", return_value="image"):
        box = Sandbox(case, "image")
    flags = ["draft_quality", "failure_repair", "iterative_repair", "progress_repair", "restore_teardown"]
    draft = iter([PREVIOUS, BROKEN])
    fixed = BROKEN.replace("        client.cleanup()\n", "")

    def respond(**kw):
        direct = {tool["function"]["name"] for tool in kw["tools"]} == {"submit_test"}
        code = next(draft) if direct else "revision"
        args = json.dumps(dict(source=code, behavior="exercise resource"))
        action = dict(id=sha(code.encode())[:10], type="function", function=dict(name="submit_test", arguments=args))
        return ModelResponse(id="fixture", choices=[dict(message=dict(role="assistant", content=None,
                             tool_calls=[action]), finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=40, completion_tokens=10))

    def verify(data, repeats):
        code = data.decode()
        if code == BROKEN:
            return broken_cleanup(code)
        row = example(code, eligible=())
        if code == fixed and success:
            row.update(behavioral_candidate=True, stable_flip=True)
            for obs in row["observations"]:
                if obs["revision"] == "base":
                    obs.update(status="assertion_failure", exception="AssertionError")
        return row

    box.verify = verify
    arms = ("baseline", "guided")
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path, arms=arms,
                      refinement_protocol="matched", direct_draft=True, dispatch_limit=2,
                      draft_dispatch_limit=2, writer_interventions=flags)
    ledger = tmp_path / "draft/draft-quality.json"
    record = json.loads(ledger.read_bytes())
    assert record["extra_dispatches"] == 1 and len(record["attempts"]) == 3
    assert record["teardown"]["output"] == sha(fixed.encode())
    assert (tmp_path / "baseline/candidate-1.py").read_text() == (fixed if success else PREVIOUS)
    assert not _draft_quality_errors(tmp_path, arms, 2, iterative=True, progress=True, teardown=True)
    assert _draft_quality_errors(tmp_path, arms, 2, iterative=True, progress=True)
    record["teardown"]["checkpoint"] = sha(b"other")
    ledger.write_text(json.dumps(record))
    assert _draft_quality_errors(tmp_path, arms, 2, iterative=True, progress=True, teardown=True)


def test_placeholder_does_not_displace_or_restore_real_setup(tmp_path):
    from evalium.generation.repair_progress import progress_note

    def artifact(source, name):
        code = f"import unittest\nclass T(unittest.TestCase):\n    def test_x(self): {source}"
        (tmp_path / name).write_text(code)
        return dict(example(code), artifact=name)

    empty = artifact("self.assertTrue(True)", "empty.py")
    main = artifact("self.assertTrue(True)\nif __name__ == '__main__': unittest.main()", "guard.py")
    real = artifact("run_operation(); self.assertTrue(True)", "real.py")
    assert checkpoint(empty, real, stage=tmp_path) is real
    assert checkpoint(real, empty, stage=tmp_path) is real
    note = progress_note([empty], empty, stage=tmp_path)
    assert note["empty_test"] == empty["sha256"] and "runnable" not in note
    assert progress_note([real, empty], real, stage=tmp_path)["restore"]
    broken = artifact("self.assertEqual(run_operation(), 1)", "failed.py")
    for obs in broken["observations"]:
        obs.update(status="assertion_failure", exception="AssertionError", failure_fingerprint="x")
    assert checkpoint(empty, broken, stage=tmp_path) is broken
    assert checkpoint(real, broken, stage=tmp_path) is real
    assert checkpoint(broken, main, stage=tmp_path) is broken
    assert "runnable" not in progress_note([broken, main], broken, stage=tmp_path)
    (tmp_path / "empty.py").write_text("pass")
    with pytest.raises(ValueError, match="digest mismatch"):
        checkpoint(empty, real, stage=tmp_path)


def test_unfinished_trigger_is_not_promoted_but_can_be_repaired_in_place():
    from evalium.generation.repair_progress import progress_note
    from evalium.generation.repair_loop import repair_prompt
    from evalium.generation.failure_repair import repair_evidence

    old, latest = example("old"), example("new", (1,))
    for ob in latest["observations"]:
        ob.update(status="error", exception="AttributeError", failure_fingerprint="a", test_line=13)
    assert checkpoint(old, latest) is old
    assert progress_note([old, latest], old)["restore"]
    enabled = progress_note([old, latest], old, retain_trigger=True)
    assert not enabled["restore"]
    assert enabled["retain_trigger"]["current_lines"] == 1
    step = dict(progress=enabled, evidence=repair_evidence(latest), after_import=False)
    assert "Repair that test in place" in repair_prompt(step)
    assert progress_note([example("lost", (2,)), latest], example("lost", (2,)), retain_trigger=True)["restore"]
    latest["observations"][-1]["test_body_changed_lines"]["lib.py"]["hit"] = ()
    assert progress_note([old, latest], old, retain_trigger=True)["restore"]
    latest["observations"][-1]["test_body_coverage_measured"] = False
    assert progress_note([old, latest], old, retain_trigger=True)["restore"]


@pytest.mark.parametrize("site", ["representation_boundary", "module_argument"])
def test_shared_repair_sites_are_anchored_to_writer_code(tmp_path, site):
    from evalium.generation.failure_repair import repair_evidence
    from evalium.generation.repair_loop import repair_prompt
    from evalium.generation.repair_progress import progress_note

    row = example("draft")
    row["artifact"] = "draft.py"
    if site == "representation_boundary":
        source = "self.assertEqual(record.data, [1])"
        obs = dict(status="assertion_failure", exception="AssertionError", detail="AssertionError: SECRET",
                   assertion_operands=dict(left_type="builtins.str", right_type="builtins.list"))
        unrelated = "self.assertNotEqual(record.data, [1])"
    else:
        source = "with registry('my_fixture'):\n    pass"
        obs = dict(status="error", exception="ModuleNotFoundError",
                   detail="SECRET\nModuleNotFoundError: No module named 'my_fixture'")
        unrelated = "with registry('real_package'):\n    pass"
    for o in row["observations"]:
        o.update(**obs, test_line=1, in_test_body=True, failure_fingerprint="a" * 64)

    def render(code):
        (tmp_path / row["artifact"]).write_text(code)
        row["sha256"] = sha(code.encode())
        return progress_note([row], row, stage=tmp_path)

    note = render(source)
    assert note["repair_site"] == {"kind": site, "line": 1}
    prompt = repair_prompt(dict(evidence=repair_evidence(row), after_import=False, progress=note))
    assert "SECRET" not in prompt
    assert ("before conversion" if site == "representation_boundary" else "real fixture classes") in prompt
    (tmp_path / row["artifact"]).write_text("pass")
    with pytest.raises(ValueError, match="digest"):
        progress_note([row], row, stage=tmp_path)
    assert "repair_site" not in render(unrelated)
    row["observations"][0]["test_line"] = 2
    assert "repair_site" not in render(source)
    row["observations"][0]["test_line"] = 1
    for o in row["observations"][:2]:
        if site == "representation_boundary":
            o["assertion_operands"] = dict(left_type="builtins.int", right_type="builtins.list")
        else:
            o["detail"] = "ModuleNotFoundError: No module named 'different'"
    assert "repair_site" not in render(source)


@pytest.mark.parametrize("check, flagged", [
    ("self.assertTrue(any(isinstance(item, Node) for item in result.parts))", True),
    ("assert type(result[0]) is Node", True),
    ("self.assertEqual(repr(result), 'a')", True),
    ("self.assertEqual(vars(result), {})", True),
    ("self.assertIsInstance(result, Node)", False),
    ("self.assertTrue(any(x > 0 for x in result))", False),
    ("self.assertEqual(result.evaluate(data), 3)", False),
    ("self.assertEqual(result, 3, repr(result))", False),
    ("self.assertTrue(flag); self.assertEqual(repr(result), 'a')", False),
])
def test_structural_feedback_is_a_question_about_the_oracle(tmp_path, check, flagged):
    from evalium.generation.failure_repair import repair_evidence
    from evalium.generation.repair_loop import repair_prompt
    from evalium.generation.repair_progress import progress_note

    code = f"class T:\n    def test_rule(self):\n        {check}\n"
    row = example(code)
    row["artifact"] = "probe.py"
    (tmp_path / row["artifact"]).write_text(code)
    for obs in row["observations"]:
        base = obs["revision"] == "base"
        obs.update(status="error" if base else "assertion_failure", test_line=2 if base else 3,
                   in_test_body=True, exception="TypeError" if base else "AssertionError",
                   failure_fingerprint="a" * 64, detail="PRIVATE_VALUE")
    note = progress_note([row], row, stage=tmp_path)
    assert ("repair_site" in note) == flagged
    prompt = repair_prompt(dict(progress=note, evidence=repair_evidence(row), after_import=False))
    assert ("preserve the exact check" in prompt) == flagged
    assert "PRIVATE_VALUE" not in prompt
    assert not row["behavioral_candidate"]
    row["observations"][-1]["test_line"] = 2
    assert "repair_site" not in progress_note([row], row, stage=tmp_path)


def test_path_coercion_needs_matching_callee_and_repeated_keyword(tmp_path):
    from evalium.generation.failure_repair import repair_evidence
    from evalium.generation.repair_loop import repair_prompt
    from evalium.generation.repair_progress import progress_note

    code = "build(folder=str(root))"
    row = example(code)
    row["artifact"] = "draft.py"
    detail = ('  File "/repo/pkg.py", line 44, in build\n'
              '    result = folder / "PRIVATE_VALUE"\n             ~~~~~~~^~~~~~~~~~~~~~~~~\n'
              "TypeError: unsupported operand type(s) for /: 'str' and 'str'")
    for obs in row["observations"]:
        obs.update(status="error", in_test_body=True, exception="TypeError", test_line=1,
                   detail=detail, failure_fingerprint="a" * 64)

    def note(source):
        (tmp_path / row["artifact"]).write_text(source)
        row["sha256"] = sha(source.encode())
        return progress_note([row], row, stage=tmp_path)

    progress = note(code)
    assert progress["repair_site"] == dict(kind="path_coercion", line=1, parameter="folder", variable="root")
    msg = repair_prompt(dict(progress=progress, evidence=repair_evidence(row), after_import=False))
    assert "pass it directly" in msg and "PRIVATE_VALUE" not in msg
    for other in ("build(folder=root)", "build(name=str(root))", "build(str(root))",
                  "build(folder=str(root)); run(folder=str(second))"):
        assert "repair_site" not in note(other)
    row["observations"][0]["detail"] = detail.replace("folder", "elsewhere")
    assert "repair_site" not in note(code)


def test_path_annotation_comes_only_from_visible_base_helper(tmp_path):
    from evalium.generation.tools.submission import CandidateReviewer, SubmitTest
    from types import SimpleNamespace

    for rev in ("base", "head"):
        path = tmp_path / rev / "testing"
        path.mkdir(parents=True)
        (path / "api.py").write_text(
            f"from {rev}_lib import Folder as F\ndef build(folder: F):\n    return folder / 'result'\n"
        )
    source = "build(folder=str(root))"
    row = example(source)
    for obs in row["observations"]:
        obs.update(status="error", in_test_body=True, exception="TypeError", test_line=1,
                   detail=('  File "/repo/testing/api.py", line 3, in build\n'
                           '    return folder / \'result\'\n'
                           "TypeError: unsupported operand type(s) for /: 'str' and 'str'"),
                   failure_fingerprint="a" * 64)
    sandbox = SimpleNamespace(changed={}, case=SimpleNamespace(
        base=tmp_path / "base", head=tmp_path / "head", instance=SimpleNamespace(context=[])),
        verify=lambda *args, **kwargs: row)
    writer = CandidateReviewer(sandbox, tmp_path, False, grounded_tools=True, adaptive_writer=True)
    action = SubmitTest(source=source, behavior="Check export of a result")
    feedback = json.loads(writer(action).payload)
    assert feedback["path_contract"] == dict(parameter="folder", base_annotation="base_lib.Folder",
                                               path="testing/api.py", line=3)
    for obs in row["observations"]:
        obs["detail"] = obs["detail"].replace("/repo/testing/", "/repo/../head/testing/")
    assert "path_contract" not in json.loads(writer(action).payload)
