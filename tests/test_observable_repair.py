import pytest

from evalium.benchmark import generation_arms
from evalium.case import sha
from evalium.generation.observable_repair import observable_hint
from evalium.generation.prompts import prompt_manifest
from evalium.generation.repair_loop import repair_prompt


def draft(tmp_path, check, line=4):
    source = ("class Case(unittest.TestCase):\n    def test_issue(self):\n"
              "        output = api()\n        " + check + "\n").encode()
    (tmp_path / "example.py").write_bytes(source)
    head = dict(revision="head", test_line=line, status="assertion_failure", in_test_body=True,
                detail="hidden outcome")
    row = dict(artifact="example.py", sha256=sha(source), observations=[head, head.copy()])
    return row, dict(kind="assertion", test_line=line, revision="head")


@pytest.mark.parametrize(("check", "expected"), [
    ("self.assertIn('expected', repr(output))", "representation"),
    ("self.assertNotIn(42, output, repr(diagnostic))", "absence"),
    ("self.assertIsNone(output)", "absence"),
    ("self.assertTrue(output)", "predicate"),
    ("self.assertRaises(ValueError, output)", "exception"),
    ("self.assertEqual(output, [1])", "collection"),
    ("assert output == 12345, repr(output)", "value"),
])
def test_focus_from_check_only(tmp_path, check, expected):
    row, ev = draft(tmp_path, check)
    hint = observable_hint(tmp_path, row, ev)
    assert hint["focus"] == expected and hint["producer_line"] == 3
    step = dict(after_import=False, progress={"recent_outcomes": ["assertion"]}, evidence=ev)
    default = repair_prompt(step)
    prompt = repair_prompt(dict(step, observable=hint))
    assert default != prompt and "line 3" in prompt and "line 4" in prompt
    assert "hidden outcome" not in prompt and "12345" not in prompt and "diagnostic)" not in prompt


def test_require_consistent_and_unambiguous_source(tmp_path):
    row, ev = draft(tmp_path, "assert output; assert other")
    assert observable_hint(tmp_path, row, ev) is None
    row, ev = draft(tmp_path, "self.assertEqual(\n            output, 2)", line=5)
    assert observable_hint(tmp_path, row, dict(ev, kind="assertion_types"))["focus"] == "types"
    assert observable_hint(tmp_path, row, dict(ev, revision="base")) is None
    row["observations"][1]["test_line"] = 3
    assert observable_hint(tmp_path, row, ev) is None
    row["observations"][1]["test_line"] = 5
    row["sha256"] = "tampered"
    with pytest.raises(ValueError, match="digest"):
        observable_hint(tmp_path, row, ev)


def test_observable_is_separately_registered():
    with pytest.raises(ValueError, match="requires progress"):
        generation_arms(writer_interventions=["observable_repair"])
    before = prompt_manifest("testing", "matched", writer_interventions=["progress_repair"])
    after = prompt_manifest("testing", "matched", writer_interventions=["progress_repair", "observable_repair"])
    assert "observable_repair_sha256" not in before and after["observable_repair_sha256"]
    assert "observable_repair.toml" in after["asset_sha256"]


def test_audit_recomputes_the_hint_from_the_screened_file(tmp_path):
    from evalium.generation.failure_repair import repair_evidence
    from evalium.leakage.repair_loop import verify_iterations

    row, _ = draft(tmp_path, "self.assertTrue(output)")
    row.update(behavioral_candidate=False, stable_flip=False)
    for ob in row["observations"]:
        ob.update(test="issue", exception="AssertionError", failure_fingerprint="failure")
    row["observations"] += [dict(ob, revision="base") for ob in row["observations"]]
    evidence = repair_evidence(row)
    step = dict(input=row["sha256"], evidence=evidence, calls=1, output=None, after_import=False,
                progress={"recent_outcomes": ["assertion"], "earlier_outcomes": 0},
                observable=observable_hint(tmp_path, row, evidence))
    prompt = repair_prompt(step)
    step["prompt_sha256"] = sha(prompt.encode())
    record = dict(action="iterative", mechanical=False, draft_dispatches=1, extra_dispatches=1,
                  steps=[step], anchor_sha256=row["sha256"], stop="no_new_submission")
    traces = {"chat": [{"llm_message": {"role": "user", "content": [{"text": prompt}]}}]}
    usage = dict(dispatch_limit=2, dispatch_count=2, sdk_turns=[
        {}, dict(conversation_id="chat", start_event_index=1, event_count=0)])
    args = (record, [row], row, usage, 2, traces)
    kwargs = dict(stage=tmp_path, progress=True, prerequisites=False)
    assert verify_iterations(*args, observable_repair=True, **kwargs) is row
    with pytest.raises(ValueError, match="unexpected observable"):
        verify_iterations(*args, **kwargs)
    step["observable"]["focus"] = "types"
    with pytest.raises(ValueError, match="inconsistent observable"):
        verify_iterations(*args, observable_repair=True, **kwargs)


def test_joint_repair_traces_input_and_retains_other_outputs(tmp_path):
    from evalium.generation.joint_repair import joint_hint

    first, ev = draft(tmp_path, "self.assertTrue(output.ready)\n        "
                      "self.assertEqual(output.text, 12345)\n        self.assertTrue(output.offset)", line=5)
    trace = joint_hint(tmp_path, first, first, observable_hint(tmp_path, first, ev))
    assert trace == dict(check=5, calls=[3], defaults=True, before_failure=[4], related=[4, 6])
    prompt = repair_prompt(dict(after_import=False, evidence=ev, progress={"earlier_outcomes": 1}, joint=trace))
    assert "L5" in prompt and "12345" not in prompt
    fixed = repair_prompt(dict(after_import=False, evidence=ev, progress={"earlier_outcomes": 1},
                               joint=trace, observable=observable_hint(tmp_path, first, ev)))
    assert "Choose the stimulus and assertion together" in fixed
    assert "plausible partial fix" in fixed and "Defer extra contrasts" not in fixed
    new = (tmp_path / first["artifact"]).read_text().splitlines()
    new = "\n".join(new[:5]).replace("api()", "api(mode=1)").encode()
    (tmp_path / "new.py").write_bytes(new)
    row = dict(first, artifact="new.py", sha256=sha(new))
    trace = joint_hint(tmp_path, first, row, observable_hint(tmp_path, row, ev))
    assert trace["changed_from_first"] == [6] and not trace["defaults"]
    with pytest.raises(ValueError, match="digest"):
        joint_hint(tmp_path, first, dict(row, sha256="bad"), None)


def test_joint_policy_requires_observable_repair():
    with pytest.raises(ValueError, match="requires observable_repair"):
        generation_arms(writer_interventions=["joint_repair"])
    manifest = prompt_manifest("testing", "matched", writer_interventions=[
        "progress_repair", "observable_repair", "joint_repair"])
    assert "joint_repair.toml" in manifest["asset_sha256"] and manifest["joint_repair_sha256"]


def test_invalid_tool_evidence_needs_one_unexecuted_linked_call():
    from evalium.generation.joint_repair import rejected_submit

    call = dict(kind="ActionEvent", tool_name="submit_test", tool_call_id="a", tool_call={"arguments": "private"})
    error = dict(kind="AgentErrorEvent", tool_name="submit_test", tool_call_id="a",
                 validation_errors=[{"loc": ["behavior"]}, {"loc": ["private"]}])
    assert rejected_submit([call, error]) == {"arguments_sha256": sha(b"private"), "fields": ["behavior"]}
    assert not rejected_submit([call, dict(error, tool_call_id="b")])
    assert not rejected_submit([call, error, call])
    assert not rejected_submit([error, call])
    assert not rejected_submit([dict(call, tool_call={"arguments": "private", "id": "b"}), error])
    malformed = dict(error, validation_errors=None)
    assert rejected_submit([call, malformed])["malformed_json"]
    assert not rejected_submit([dict(call, tool_call={"arguments": "{}"}), malformed])
    assert not rejected_submit([dict(call, action={"source": "file"}), error])
    assert not rejected_submit([call, error, {"kind": "ObservationEvent"}])


@pytest.mark.parametrize("kind, joint, expected", [
    ("import", {"calls": [3], "check": 4}, "setup"),
    ("passes_both", {"calls": [3], "check": 4}, "contrast"),
    ("passes_both", {"related": [5]}, "trigger"),
    ("attribution", {"related": [5]}, "trigger"),
    ("assertion", {"calls": [3], "check": 4}, "local"),
    ("assertion", {"calls": [3], "check": 4, "defaults": True}, "contrast"),
    ("assertion_types", {"calls": [3], "check": 4, "related": [5]}, "contrast"),
    ("assertion", {"before_failure": [3], "related": [3, 4, 5]}, "preserve"),
    ("assertion", {}, "none"),
])
def test_adaptive_repair_uses_only_available_evidence(kind, joint, expected):
    from evalium.generation.adaptive_joint import repair_mode

    step = dict(after_import=False, progress={"earlier_outcomes": 0}, evidence={"kind": kind})
    if kind.startswith("assertion"):
        step["observable"] = dict(line=4, check="assertTrue", focus="value")
    if joint:
        step["joint"] = joint
    mode = repair_mode(step)
    assert mode == expected
    original = repair_prompt(step)
    message = repair_prompt(dict(step, joint_mode=mode))
    assert ("Trace " in message and "discriminating input" in message) == (mode == "contrast")
    if mode == "preserve":
        assert "checks [3]" in message and "outputs at [5]" in message
    if mode == "none":
        assert original == message
    assert repair_mode(dict(step, retry_invalid={"fields": ["source"]})) == "resubmit"
    if joint:
        assert repair_mode(dict(step, progress={"restore": True})) in {"contrast", "trigger"}


def test_adaptive_repair_manifest_pins_policy():
    with pytest.raises(ValueError, match="requires joint_repair"):
        generation_arms(writer_interventions=["adaptive_joint_repair"])
    flags = ["progress_repair", "observable_repair", "joint_repair"]
    fixed = prompt_manifest("testing", "matched", writer_interventions=flags)
    adaptive = prompt_manifest("testing", "matched", writer_interventions=flags + ["adaptive_joint_repair"])
    assert "adaptive_joint_repair_sha256" not in fixed and adaptive["adaptive_joint_repair_sha256"]
    assert "adaptive_joint.toml" not in fixed["asset_sha256"]
    assert adaptive["asset_sha256"]["adaptive_joint.toml"]


def test_fixed_joint_targets_the_full_statement_and_never_an_unrelated_call(tmp_path):
    from evalium.generation.joint_repair import joint_hint

    row, evidence = draft(tmp_path, "self.assertEqual(\n            api(2),\n            12345,\n        )", line=6)
    observed = observable_hint(tmp_path, row, evidence)
    hint = joint_hint(tmp_path, row, row, observed, evidence=evidence)
    assert hint["check"] == 4 and hint["calls"] == [5]
    prompt = repair_prompt(dict(evidence=evidence, observable=observed, progress={"earlier_outcomes": 0},
                                joint=hint, after_import=False))
    assert "plausible partial fix" in prompt and "L4" in prompt and "12345" not in prompt
    assert joint_hint(tmp_path, row, row, None, evidence={"kind": "variable_assertion"}) is None
    nested, evidence = draft(tmp_path, "self.assertTrue(output)\n        if output:\n            self.assertTrue(api())",
                             line=6)
    hint = joint_hint(tmp_path, nested, nested, observable_hint(tmp_path, nested, evidence), evidence=evidence)
    assert "check" not in hint and "calls" not in hint
