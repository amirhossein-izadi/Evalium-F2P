import unittest
from unittest.mock import Mock

import pytest

from evalium.benchmark import generation_arms
from evalium.generation.scenario import extend_scenario, supports_extension
from evalium.oracles import audit_assertion
from evalium.review import method_excerpt
from evalium.semantic_judge import blind_payload
from evalium.worker.candidate import run_suite


DRAFT = """import unittest
from math import floor as convert
class Regression(unittest.TestCase):
    def test_issue(self):
        self.assertEqual(convert(1.9), 1)
        return

if __name__ == '__main__':
    unittest.main()
"""
EXTRA = DRAFT.replace("floor", "ceil").replace("1.9), 1", "1.1), 2")


def test_preserves_both_oracles_across_return_and_import_shadowing():
    for draft, extra, expected_failures in [
        (DRAFT, EXTRA, 0),
        (DRAFT.replace("1.9), 1", "1.9), 2"), EXTRA, 1),
        (DRAFT, EXTRA.replace("1.1), 2", "1.1), 1"), 1),
    ]:
        namespace = {}
        exec(extend_scenario(draft, extra), namespace)
        suite = unittest.TestLoader().loadTestsFromTestCase(namespace["Regression"])
        result = unittest.TestResult()
        suite.run(result)
        assert result.testsRun == 1 and not result.errors
        assert len(result.failures) == expected_failures


@pytest.mark.parametrize("source", [
    "not python!", "", "setup()\n" + DRAFT, DRAFT.replace("test_issue", "setUp"),
    DRAFT.replace("    def", "    @unittest.skip('skip')\n    def"),
    DRAFT.replace("return", "yield 1"), DRAFT.replace("import unittest", "from module import *"),
])
def test_rejects_unsupported_setup(source):
    assert not supports_extension(source)
    with pytest.raises((ValueError, SyntaxError)):
        extend_scenario(DRAFT, source)


def test_rejects_duplicate_and_oversized_scenarios():
    with pytest.raises(ValueError, match="Repeated"):
        extend_scenario(DRAFT, DRAFT)
    with pytest.raises(ValueError, match="explicit check"):
        extend_scenario(DRAFT, EXTRA.replace("self.assertEqual(convert(1.1), 2)", "convert(1.1)"))
    with pytest.raises(ValueError, match="limit"):
        extend_scenario(DRAFT, EXTRA.replace("return", repr("x" * 9800)))


def test_blind_review_and_assertion_diagnostic_see_nested_checks(tmp_path):
    source = extend_scenario(DRAFT.replace("1.9), 1", "1.9), 2"), EXTRA)
    excerpt = method_excerpt(source.decode(), ["Regression", "test_issue"])
    item = {"source": excerpt, "base_failure": {"exception": "AssertionError"}}
    payload = blind_payload({"issue": "", "production_diff": ""}, item, {"scenarios": [], "blind_expected": []})
    assert payload["test_source"].count("self.assertEqual") == 2
    path = tmp_path / "test.py"
    path.write_bytes(source)
    namespace = {}
    exec(compile(source, str(path), "exec"), namespace)
    suite = unittest.TestLoader().loadTestsFromTestCase(namespace["Regression"])
    failure = run_suite(suite, path, Mock())
    assert failure["in_test_body"] and failure["test_line"] != failure["assertion_line"]
    box = Mock()
    box.observe.side_effect = lambda side, _: {"revision": side, "status": "passed", "test": failure["test"]}
    score = {"behavioral_candidate": True, "p2p": {"passed": True},
             "observations": [dict(failure, revision="base")] * 3}
    diagnostic = audit_assertion(box, source, score)
    assert diagnostic["status"] == "base_passes_without_check"
    assert diagnostic["line"] == failure["assertion_line"]


def test_extension_is_limited_to_matched_runs_without_preview():
    flags = ["scenario_extension"]
    assert list(generation_arms(refinement_protocol="matched", writer_interventions=flags)) == ["baseline", "guided"]
    with pytest.raises(ValueError, match="scenario_extension"):
        generation_arms(writer_interventions=flags)
    with pytest.raises(ValueError, match="scenario_extension"):
        generation_arms(refinement_protocol="matched", writer_interventions=flags + ["check_test"])
    for other in ("paired_focus", "coverage_context", "preserve_on_gain"):
        with pytest.raises(ValueError, match="scenario_extension"):
            generation_arms(refinement_protocol="matched", writer_interventions=flags + [other])


def test_preservation_is_free_on_ties_and_cannot_replace_a_better_revision(tmp_path):
    from evalium.case import sha
    from evalium.generation.scenario import screen_preservation
    from evalium.generation.selection import select_candidate
    from evalium.generation.tools.submission import CandidateReviewer

    def observation(points):
        return {"revision": "head", "status": "passed",
                "changed_lines": {"product.py": {"eligible": [1, 2], "hit": points}}}

    for hits, valid in [([1], True), ([1, 2], False)]:
        box = Mock()
        reviewer = CandidateReviewer(box, tmp_path, False)
        for i, source in enumerate((DRAFT, EXTRA), 1):
            name = f"candidate-{i}.py"
            (tmp_path / name).write_text(source)
            reviewer.attempts.append({"artifact": name, "sha256": sha(source.encode()), "behavior": "example",
                                      "behavioral_candidate": True, "observations": [observation([1])]})
        screen_preservation(reviewer)
        box.verify.assert_not_called()
        reviewer.attempts[1]["observations"] = [observation([1, 2])]
        box.verify.return_value = {"behavioral_candidate": valid, "observations": [observation(hits)]}
        screen_preservation(reviewer)
        box.verify.assert_called_once()
        assert select_candidate(reviewer.attempts, prefer_revision_on_tie=True)[0] is reviewer.attempts[1]
