from copy import deepcopy

import pytest

from evalium.generation.branch_repair import branch_control, branch_result
from evalium.generation.repair_loop import repair_prompt


def request(issue="Honor the configured timeout", guard="if timeout:"):
    text = f"Draft\nIssue: {issue}\nProduction diff:\n--- a/pkg.py\n+++ b/pkg.py\n@@ -3,0 +4,1 @@\n+{guard}"
    return [{"llm_message": {"role": "user", "content": [{"text": text}]}}]


def sample(*arcs, status="passed"):
    data = {"pkg.py": {"eligible": [[4, 5], [4, -1]], "hit": [[4, n] for n in arcs]}}
    obs = dict(status=status, revision="head", test_body_coverage_measured=True,
               test_body_changed_branches=data)
    return dict(observations=[obs, deepcopy(obs)], behavioral_candidate=True, sha256="abc")


def step(kind="passes_both"):
    return dict(progress={"earlier_outcomes": 0}, evidence={"kind": kind}, after_import=False)


def test_branch_control_pairs_exits_and_does_not_supply_oracle():
    row = sample(-1)
    row["observations"].append(dict(revision="base", detail="secret"))
    s = step()
    s["branch_control"] = ctrl = branch_control(s, row, request())
    assert ctrl == dict(path="pkg.py", line=4, taken=-1, other=5, passed=True, source="abc", issue_terms=["timeout"])
    s["joint_mode"] = "opposite"
    prompt = repair_prompt(s)
    assert "pkg.py L4" in prompt and "→exit" in prompt and "→L5" in prompt and "secret" not in prompt
    assert branch_result(ctrl, sample(-1, 5)) == "both"
    assert branch_result(ctrl, sample(-1)) == "original_only"
    assert branch_result(ctrl, sample(5)) == "lost"
    assert branch_result(ctrl, sample()) == "neither"
    assert branch_result(ctrl, dict(row, behavioral_candidate=False)) == "unmeasured"


@pytest.mark.parametrize("change", ["unstable", "absent", "unmeasured", "changed", "single", "all", "none"])
def test_uncertain_or_complete_branches_do_not_trigger(change):
    row = sample(5)
    second = row["observations"][1]
    data = second["test_body_changed_branches"]["pkg.py"]
    if change == "unstable":
        data["hit"].append([4, -1])
    elif change == "absent":
        del second["test_body_changed_branches"]
    elif change == "unmeasured":
        second["test_body_coverage_measured"] = False
    elif change == "changed":
        data["eligible"].append([4, 6])
    elif change == "single":
        row["observations"].pop()
    elif change == "all":
        row = sample(-1, 5)
    else:
        row = sample()
    assert branch_control(step(), row, request()) is None


def test_failed_oracle_is_not_treated_as_a_valid_control():
    s = dict(step("assertion"), observable={"line": 9})
    assert branch_control(s, sample(5, status="assertion_failure"), request())["passed"] is False
    assert not branch_control(step("import"), sample(5), request())
    assert not branch_control(dict(step(), retry_invalid={"fields": ["source"]}), sample(5), request())
    assert branch_control(dict(step("import"), progress={"restore": True}), sample(5), request())["passed"]


def test_branch_policy_is_explicit_and_pinned():
    from evalium.benchmark import generation_arms
    from evalium.generation.prompts import prompt_manifest

    with pytest.raises(ValueError, match="branch_repair requires adaptive_joint_repair"):
        generation_arms(writer_interventions=["branch_repair"])
    base = ["progress_repair", "observable_repair", "joint_repair", "adaptive_joint_repair"]
    original = prompt_manifest("testing", "matched", writer_interventions=base)
    branch = prompt_manifest("testing", "matched", writer_interventions=base + ["branch_repair"])
    assert "branch_repair_sha256" not in original and branch["branch_repair_sha256"]
    assert "branch_repair.toml" not in original["asset_sha256"]
    assert branch["asset_sha256"]["branch_repair.toml"]


def test_single_strongest_guard_beats_file_order_and_abstains_on_ties():
    row = sample(5)
    for obs in row["observations"]:
        data = obs["test_body_changed_branches"]["pkg.py"]
        data["eligible"].extend([[8, 9], [8, -1]])
        data["hit"].append([8, 9])
    events = request("Keep expired sessions", "if timeout:")
    text = events[0]["llm_message"]["content"][0]
    text["text"] += "\n@@ -7,0 +8,1 @@\n+if expired_sessions:"
    assert branch_control(step(), row, events)["line"] == 8
    text["text"] = text["text"].replace("if timeout:", "if sessions:")
    assert branch_control(step(), row, events)["line"] == 8
    text["text"] = text["text"].replace("if sessions:", "if sessions_expired:")
    assert branch_control(step(), row, events) is None


def test_no_unrelated_moved_or_new_parameter_guard_or_later_hints():
    row = sample(5)
    assert not branch_control(step(), row, request("Preserve asynchronous callbacks") + request())
    for old in ("-if timeout:", "+def update(timeout=None):", "+def update(\n+    timeout=None,\n+):"):
        events = request()
        part = events[0]["llm_message"]["content"][0]
        added = sum(line.startswith("+") for line in old.splitlines())
        part["text"] = part["text"].replace("@@ -3,0 +4,1 @@", f"@@ -3,1 +{4-added},{added+1} @@\n{old}")
        assert branch_control(step(), row, events) is None
    s = dict(step(), joint={"check": 4, "calls": [2]})
    assert repair_prompt(dict(s, joint_mode="fixed")) == repair_prompt(s)
