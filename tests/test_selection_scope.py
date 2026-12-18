import pytest

from evalium.generation.candidates.behavioral_selection import _comparable
from evalium.generation.candidates.selection import select_candidate


def attempt(hits, *, body_lines=False, body_branches=False):
    lines = "test_body_changed_lines" if body_lines else "changed_lines"
    branches = "test_body_changed_branches" if body_branches else "changed_branches"
    observation = {
        "revision": "head", "status": "passed",
        lines: {"code.py": {"eligible": list(range(10)), "hit": list(range(hits))}},
        branches: {"code.py": {"eligible": [[1, 2]], "hit": [[1, 2]]}},
    }
    return {"observations": [observation, observation.copy()], "behavioral_candidate": True}


@pytest.mark.parametrize("scope", ["body_lines", "body_branches"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("hits", [5, 8])
def test_different_scopes_cannot_win_on_gain_or_tie(scope, reverse, hits):
    old = attempt(5, **{scope: not reverse})
    new = attempt(hits, **{scope: reverse})
    assert select_candidate([old, new], prefer_revision_on_tie=True) == (old, "first_behavioral_flip")
    assert not _comparable(old, new)


def test_rejected_scope_does_not_block_a_later_comparable_gain():
    old, foreign, valid = attempt(5), attempt(8, body_lines=True), attempt(6)
    assert select_candidate([old, foreign, valid]) == (valid, "behavioral_flip_with_additional_changed_lines")
