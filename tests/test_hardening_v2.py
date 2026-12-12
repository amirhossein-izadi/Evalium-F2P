import ast
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalium.benchmark import generation_arms
from evalium.case import sha
from evalium.generation.hardening import promotion
from evalium.generation.prompts import prompt_manifest
from evalium.generation.saturated import saturated_decision
from evalium.generation.tools.submission import CandidateReviewer, SubmitTest
from evalium.generation.training_edits import training_rivals

DRAFT = b"""class Checks:
    def test_value(self):
        self.assertEqual(convert(1), 2)
"""
ADDED = b"""        second = convert(2)
        self.assertEqual(second, 4)
"""


def test_existing_submission_reuses_evidence_without_counting_as_revision(tmp_path):
    box = Mock()
    reviewer = CandidateReviewer(box, tmp_path, False)
    reviewer.deduplicate = True
    (tmp_path / "draft.py").write_bytes(DRAFT)
    reviewer.attempts.append({"sha256": sha(DRAFT), "artifact": "draft.py"})
    result = reviewer(SubmitTest(source=DRAFT.decode(), behavior="Different description only"))
    assert json.loads(result.payload)["duplicate_of"] == "draft.py"
    box.verify.assert_not_called()
    assert len(reviewer.attempts) == 1 and not (tmp_path / "candidate-2.py").exists()
    box.verify.return_value = {}
    reviewer.feedback = Mock(return_value={})
    reviewer(SubmitTest(source=(DRAFT + ADDED).decode(), behavior="Extra behavior"))
    box.verify.assert_called_once_with(DRAFT + ADDED, repeats=2)


def test_diverse_training_avoids_base_and_head_and_respects_cap(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    old = "def f(value):\n    if isinstance(value, bytes):\n        return bytes(value)\n"
    new = old.replace("value, bytes", "value, (bytes, bytearray)")
    for path, code in ((base, old), (head, new)):
        path.mkdir()
        (path / "feature.py").write_text(code)
    box = SimpleNamespace(case=SimpleNamespace(base=base, head=head), changed={"feature.py": {2}})
    assert not training_rivals(box)
    edits = training_rivals(box, diverse=True)
    assert list(edits) == list(training_rivals(box, diverse=True))
    assert {e.change for e in edits.values()} == {"omit one accepted type", "exclude empty inputs"}
    assert all(ast.dump(ast.parse(e.content)) not in {ast.dump(ast.parse(x)) for x in (old, new)}
               for e in edits.values())
    (head / "feature.py").write_text("def f(a,b):\n    return 1 if a > b else 0\n")
    edits = training_rivals(box, diverse=True)
    assert len(edits) == 3
    assert any("boundary" in e.change for e in edits.values())


def test_interventions_are_identifiable():
    with pytest.raises(ValueError, match="requires a hardening"):
        generation_arms(writer_interventions=["hardening_v2"])
    manifest = prompt_manifest("testing", "hardening", True,
                               writer_interventions=["hardening_v2", "deduplicate_submissions"])
    assert "saturated.py" in manifest["hardening_v2_sha256"]
    assert "deduplicate_submissions.md" in manifest["asset_sha256"]


def screen(path, source, hits):
    path.write_bytes(source)
    obs = dict(revision="head", status="passed", test="case", test_body_coverage_measured=True,
               test_body_changed_lines={"lib.py": {"eligible": [1, 2], "hit": hits}},
               test_body_changed_branches={})
    return dict(artifact=path.name, sha256=sha(source), reference_eligible=True,
                outcomes={"edit": "rejected"}, observations=[obs, obs.copy()])


@pytest.mark.parametrize("condition", [
    "valid", "changed_old", "rebind", "no_gain", "unmeasured", "lost", "unresolved",
    "control_failed", "unsaturated", "abstain", "wrong_predicate", "no_rivals", "tamper",
])
def test_saturation_fallback_requires_independent_support(tmp_path, condition):
    a = screen(tmp_path / "a.py", DRAFT, [1])
    revision = DRAFT + ADDED
    if condition == "changed_old":
        revision = revision.replace(b"convert(1)", b"convert(3)")
    if condition == "rebind":
        revision = revision.replace(b"second", b"convert")
    b = screen(tmp_path / "b.py", revision, [1] if condition == "no_gain" else [1, 2])
    controls = {"edit": {"status": "passed"}}
    if condition == "unmeasured":
        b["observations"][1]["test_body_coverage_measured"] = False
    if condition == "lost":
        b["outcomes"]["edit"] = "accepted"
    if condition == "unresolved":
        a["outcomes"]["edit"] = "inconclusive"
    if condition == "control_failed":
        controls["edit"]["status"] = "error"
    if condition == "unsaturated":
        a["outcomes"]["edit"] = b["outcomes"]["edit"] = "accepted"
    if condition == "no_rivals":
        a["outcomes"].clear()
        b["outcomes"].clear()
        controls.clear()
    review = dict(status="abstain" if condition == "abstain" else "gap", change="add_case",
                  issue_quote="Double all inputs", evidence="Double all inputs",
                  predicate="actual == 9" if condition == "wrong_predicate" else "actual == 4")
    raw = json.dumps(review).encode()
    (tmp_path / "behavior-review.json").write_bytes(raw)
    args = (promotion(a, b), tmp_path, a, b, [a, b], controls)
    if condition == "tamper":
        with pytest.raises(ValueError, match="Review changed"):
            saturated_decision(*args, "bad")
        return
    decision = saturated_decision(*args, sha(raw))
    assert decision["promoted"] is (condition == "valid")
    assert decision["gained"] == []
