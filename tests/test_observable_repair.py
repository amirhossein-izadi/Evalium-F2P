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
