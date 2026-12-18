import os
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.generation.interventions import validate_draft_policy
from evalium.generation.prompts import prompt_manifest
from evalium.leakage.inventory import _draft_quality_errors
from evalium.provider import Provider

FLAGS = ["draft_quality", "failure_repair", "iterative_repair", "phased_draft"]
ROTATING = [*FLAGS, "dynamic_tools"]
PLAN = dict(location="lib.py", cause="entry misses the boundary", behavior="Allow equality per issue",
            trigger="entry(1)", references=["tests/test_lib.py"], assertions="Check the return value")


def run(tmp_path, actions, arms=(), flags=FLAGS, calls=4, diff="diff"):
    (tmp_path / "lib.py").write_text("def entry(x): return x >= 1")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_lib.py").write_text("def test_example(): pass")
    requests = []

    def answer(**request):
        requests.append(request)
        name, fields = actions[len(requests)-1]
        action = dict(id=f"call{len(requests)}", type="function",
                      function=dict(name=name, arguments=json.dumps(fields)))
        return ModelResponse(id=f"fixture{len(requests)}", choices=[dict(message=dict(role="assistant", content=None,
            tool_calls=[action]), finish_reason="tool_calls")], usage=dict(prompt_tokens=55, completion_tokens=12))

    def verify(data, repeats):
        ok = data == b"fixed"
        rows = [dict(revision=side, test="t", status="assertion_failure" if ok and side=="base" else "passed")
                for side in ("base", "head") for _ in range(repeats)]
        return dict(behavioral_candidate=ok, stable_flip=ok, observations=rows)

    case = SimpleNamespace(base=tmp_path, head=tmp_path, patch=diff,
                           instance=SimpleNamespace(issue="Allow equality", context=["lib.py"]))
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answer):
        generate_pair(SimpleNamespace(case=case, changed={}, verify=verify),
                      Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path, arms=arms,
                      refinement_protocol="matched", direct_draft=True, dispatch_limit=calls,
                      draft_dispatch_limit=calls, writer_interventions=flags)
    tools = [{t["function"]["name"] for t in req["tools"]} for req in requests]
    record = json.loads((tmp_path / "draft/handoff.json").read_bytes())
    return tools, requests, record


def test_phased_writer_keeps_evidence_and_repair(tmp_path):
    tools, requests, record = run(tmp_path, [
        ("read_source", {"path": "lib.py"}),
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Check equality", "source": "draft"}),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=ROTATING)
    assert "read_source" in tools[0] and "submit_test" not in tools[0] and "finish" not in tools[0]
    assert tools[1:] == [{"ready_to_write_test"}, {"submit_test"}, {"submit_test"}]
    assert record["plan"] == PLAN and record["dispatches"] == 2
    assert "x >= 1" in str(requests[2]["messages"])
    assert PLAN["cause"] in str(requests[2]["messages"])
    assert not _draft_quality_errors(tmp_path, [], 4, iterative=True)


def test_rejected_plan_leaves_auditable_submission_opportunity(tmp_path):
    tools, _, record = run(tmp_path, [
        ("ready_to_write_test", dict(PLAN, location="../hidden.py")),
        ("ready_to_write_test", dict(PLAN, references=["tests/secret.py"])),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ])
    assert len(tools) == 3 and "submit_test" in tools[-1]
    assert record["status"] == "fallback" and record["plan"] is None
    audit(tmp_path, FLAGS)


def test_interventions_are_separately_pinned():
    basic = prompt_manifest("testing", "matched")
    both = prompt_manifest("testing", "matched", writer_interventions=[*FLAGS, "traced_setup"])
    for key in ("handoff_sha256", "traced_setup_sha256"):
        assert key not in basic and both[key]
    with pytest.raises(ValueError):
        validate_draft_policy(FLAGS, False, 3)
    with pytest.raises(ValueError):
        validate_draft_policy([*FLAGS, "explore_draft"], False, 4)
    with pytest.raises(ValueError):
        validate_draft_policy(["traced_setup"], "routes", 4)


def test_investigation_audit_rejects_changed_plan(tmp_path):
    from evalium.leakage.handoff import verify_handoff
    from evalium.leakage.inventory import _verify_trace

    _, _, record = run(tmp_path, [
        ("ready_to_write_test", PLAN), ("submit_test", {"behavior": "Check equality", "source": "fixed"})
    ])
    stage = tmp_path / "draft"
    usage = json.loads((stage / "usage.json").read_bytes())
    traces = _verify_trace(stage, usage)
    verify_handoff(stage, usage, traces, enabled=True)
    with pytest.raises(ValueError):
        verify_handoff(stage, usage, traces, enabled=False)
    record["plan"]["cause"] = "different"
    (stage / "handoff.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verify_handoff(stage, usage, traces, enabled=True)


@pytest.mark.skipif(os.getenv("EVALIUM_DOCKER_TESTS") != "1", reason="Opt-in Docker integration")
def test_phased_writer_and_traced_setup_share_draft_with_real_execution(tmp_path):
    from pathlib import Path

    from evalium.case import Instance, prepare
    from evalium.leakage.handoff import verify_handoff, verify_traced_setup
    from evalium.leakage.inventory import _verify_trace
    from evalium.sandbox import Sandbox

    root = Path(__file__).resolve().parents[1]
    instance = Instance.load("psf__requests-1142")
    source = (root / "examples/requests-1142/test_bodyless_get.py").read_text()
    calls = []

    def answer(**request):
        names = {t["function"]["name"] for t in request["tools"]}
        if not calls:
            assert "ready_to_write_test" in names and "submit_test" not in names
            assert "traced_setup" in str(request["messages"])
            name = "ready_to_write_test"
            args = dict(location="requests/models.py", cause="Length set unconditionally",
                        trigger="Prepare a bodyless GET", references=[],
                        behavior="Per the issue, omit Content-Length", assertions="Header absent")
        else:
            assert "ready_to_write_test" not in names
            name, args = "submit_test", {"behavior": "Omit Content-Length for GET", "source": source}
        calls.append(name)
        action = dict(id=f"call{len(calls)}", type="function", function=dict(name=name, arguments=json.dumps(args)))
        return ModelResponse(id=f"fixture{len(calls)}", choices=[dict(message=dict(role="assistant", content=None,
            tool_calls=[action]), finish_reason="tool_calls")], usage=dict(prompt_tokens=55, completion_tokens=12))

    with prepare(root / ".evalium-cache", instance) as case:
        with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answer):
            forks = generate_pair(Sandbox(case, "evalium-dev:py39-pytest835"),
                                  Provider("gpt-4o-mini", SecretStr("fixture"), {}),
                                  tmp_path, direct_draft=True, refinement_protocol="matched",
                                  dispatch_limit=4, draft_dispatch_limit=4, draft_access_context="grounded_v3",
                                  writer_interventions=ROTATING + ["traced_setup"])
    stage = tmp_path / "draft"
    usage = json.loads((stage / "usage.json").read_bytes())
    verify_handoff(stage, usage, _verify_trace(stage, usage), enabled=True)
    verify_traced_setup(json.loads((stage / "base-usage.json").read_bytes()), True)
    assert usage["dispatch_count"] == 2
    assert all(forks[a][0]["behavioral_candidate"] for a in ("baseline", "guided"))


def audit(tmp_path, flags):
    from evalium.leakage.handoff import verify_handoff
    from evalium.leakage.inventory import _verify_trace

    stage = tmp_path / "draft"
    usage = json.loads((stage / "usage.json").read_bytes())
    verify_handoff(stage, usage, _verify_trace(stage, usage), enabled=True, flags=flags)


def test_normalized_plan_preserves_raw_action(tmp_path):
    annotated = dict(PLAN, location="lib.py:entry (called by public)", references=["lib.py", *PLAN["references"]])
    _, requests, record = run(tmp_path, [
        ("ready_to_write_test", annotated), ("submit_test", {"behavior": "Check equality", "source": "fixed"})
    ])
    assert record["plan"] == PLAN and annotated["location"] in str(requests[1]["messages"])
    audit(tmp_path, FLAGS)


@pytest.mark.parametrize("path", ["../lib.py", "lib.py:../hidden", "lib.py:evil()", "/lib.py", "lib.py:", "lib.py:a:b"])
def test_no_fuzzy_paths(path):
    from evalium.generation.handoff import canonical_plan

    with pytest.raises(ValueError):
        canonical_plan(dict(PLAN, location=path))


def test_unstructured_boundary(tmp_path):
    flags = [*ROTATING, "phase_only"]
    tools, _, record = run(tmp_path, [
        ("finish_investigation", {}), ("submit_test", {"behavior": "Check equality", "source": "fixed"})
    ], flags=flags)
    assert record["status"] == "transition" and record["plan"] == {}
    assert tools[1] == {"submit_test"} and "ready_to_write_test" not in tools[0]
    audit(tmp_path, flags)


def test_open_after_plan(tmp_path):
    flags = [*ROTATING, "open_writing"]
    tools, _, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN), ("read_source", {"path": "lib.py"}),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"})
    ], flags=flags)
    assert {"read_source", "submit_test"} <= tools[1] and "ready_to_write_test" not in tools[1]
    assert tools[2] == {"submit_test"}
    audit(tmp_path, flags)
    with pytest.raises(ValueError):
        audit(tmp_path, FLAGS)


def test_gating_keeps_instructions_identical(tmp_path):
    inputs = [("ready_to_write_test", PLAN), ("submit_test", {"behavior": "Check equality", "source": "fixed"})]
    for folder in ("open", "gated"):
        (tmp_path / folder).mkdir()
    gated, a, _ = run(tmp_path / "gated", inputs, flags=ROTATING)
    opened, b, _ = run(tmp_path / "open", inputs, flags=[*ROTATING, "open_writing"])
    assert gated[1] == {"submit_test"} < opened[1]
    assert a[1]["messages"][-1] == b[1]["messages"][-1]


CHALLENGE = dict(partial_fix="rejects equality", contrast="use the exact boundary",
                 basis="the issue includes equality", check="entry(1) must be true")


@pytest.mark.parametrize("challenge", [CHALLENGE, None])
def test_counterexample_contract_round_trip(tmp_path, challenge):
    flags = [*FLAGS, "counterexample_plan"]
    plan = dict(PLAN, challenge=challenge)
    _, requests, record = run(tmp_path, [
        ("ready_to_write_test", plan), ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags)
    assert record["plan"] == plan
    assert "weakest" in str(requests[1]["messages"][-1])
    assert "challenge" in str(requests[0]["tools"])
    audit(tmp_path, flags)
    record["plan"]["challenge"] = CHALLENGE if challenge is None else None
    (tmp_path / "draft/handoff.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        audit(tmp_path, flags)


def test_fixed_catalog_preserves_usage_and_phase_boundary(tmp_path):
    flags = [*FLAGS, "counterexample_plan"]
    tools, requests, record = run(tmp_path, [
        ("read_source", {"path": "lib.py"}),
        ("ready_to_write_test", dict(PLAN, challenge=CHALLENGE)),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags)
    assert record["status"] == "ready"
    assert {"read_source", "ready_to_write_test", "submit_test"} <= tools[0]
    assert all(r["tools"] == requests[0]["tools"] for r in requests)
    assert "Finish investigation" in str(requests[1]["messages"][-1])
    usage = json.loads((tmp_path / "draft/usage.json").read_bytes())
    assert len({r["tools_sha256"] for r in usage["chat_dispatches"]}) == 1
    audit(tmp_path, flags)


def test_declaration_never_grants_early_submission(tmp_path):
    _, _, record = run(tmp_path, [("submit_test", {"behavior": "Check equality", "source": "fixed"})],
                       flags=[*FLAGS, "stable_tools"])
    assert not (tmp_path / "draft/screening.json").exists()
    assert record["status"] == "no_valid_plan"


def test_inactive_tool_in_first_write_spends_remaining_call_on_submit_only(tmp_path):
    flags = [*FLAGS, "stable_tools"]
    tools, _, record = run(tmp_path, [
        ("read_source", {"path": "lib.py"}),
        ("ready_to_write_test", PLAN),
        ("read_source", {"path": "lib.py"}),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags)
    assert record["status"] == "ready"
    assert len(tools) == 4 and tools[-1] == {"submit_test"}
    usage = json.loads((tmp_path / "draft/usage.json").read_bytes())
    assert usage["dispatch_count"] == usage["dispatch_limit"] == 4
    assert sum(t["tool_actions"].get("read_source", 0) for t in usage["sdk_turns"]) == 1
    assert (tmp_path / "draft/screening.json").exists()
    audit(tmp_path, flags)


def test_inactive_batch_retry_never_grants_a_second_lookup(tmp_path):
    flags = [*FLAGS, "stable_tools"]
    tools, _, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("read_source", {"path": "lib.py"}),
        ("read_source", {"path": "lib.py"}),
    ], flags=flags, calls=6)
    assert len(tools) == 3 and tools[-1] == {"submit_test"}
    assert not (tmp_path / "draft/screening.json").exists()
    usage = json.loads((tmp_path / "draft/usage.json").read_bytes())
    assert not any(t["tool_actions"].get("read_source") for t in usage["sdk_turns"])
    audit(tmp_path, flags)


def test_structured_plan_required_for_challenge():
    with pytest.raises(ValueError):
        validate_draft_policy([*FLAGS, "phase_only", "counterexample_plan"], "grounded_v3", 6)


@pytest.mark.parametrize("line,enabled", [
    ("if x >= 1:", True), ("if isinstance(x, int):", True), ("return x if x else 1", True),
    ("return x + 1", False), ("# if x >= 1:", False),
])
def test_adaptive_route_is_decided_before_lookup_and_replayed(tmp_path, line, enabled):
    flags = [*FLAGS, "adaptive_counterexample"]
    diff = "--- a/lib.py\n+++ b/lib.py\n@@ -1 +1 @@\n-if y is None:\n+" + line + "\n"
    plan = dict(PLAN, challenge=CHALLENGE) if enabled else PLAN
    _, requests, record = run(tmp_path, [
        ("ready_to_write_test", plan), ("submit_test", {"behavior": "Check equality", "source": "fixed"})
    ], flags=flags, diff=diff)
    decision = record["counterexample_route"]
    assert decision["enabled"] is enabled
    assert ("challenge" in str(requests[0]["tools"])) is enabled
    assert requests[0]["tools"] == requests[1]["tools"]
    audit(tmp_path, flags)
    decision["signals"]["forged"] = 1
    (tmp_path / "draft/handoff.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="route"):
        audit(tmp_path, flags)


def test_phase_defaults_and_ablation_exclusions():
    assert prompt_manifest("testing", "matched", writer_interventions=FLAGS)["stable_tools"]
    assert not prompt_manifest("testing", "matched", writer_interventions=ROTATING)["stable_tools"]
    for pair in (["dynamic_tools", "stable_tools"], ["adaptive_counterexample", "counterexample_plan"],
                 ["adaptive_counterexample", "phase_only"]):
        with pytest.raises(ValueError):
            validate_draft_policy(FLAGS + pair, "grounded_v3", 6)


@pytest.mark.parametrize("line,cue", [
    ("return x, y", "multiple returned fields"), ("return x >= 1", "an input boundary"),
    ("return x + 1", None),
])
def test_late_challenge_keeps_the_plan_and_schema(tmp_path, line, cue):
    flags = [*FLAGS, "branch_counterexample"]
    diff = "--- a/lib.py\n+++ b/lib.py\n@@ -1 +1 @@\n-old\n+" + line + "\n"
    actions = [("ready_to_write_test", PLAN), ("submit_test", {"behavior": "Check equality", "source": "fixed"})]
    for name in ("control", "late"):
        (tmp_path / name).mkdir()
    _, control, _ = run(tmp_path / "control", actions, diff=diff)
    _, late, record = run(tmp_path / "late", actions, flags=flags, diff=diff)
    assert control[0]["tools"] == late[0]["tools"] == late[1]["tools"]
    assert control[0]["messages"][-1] == late[0]["messages"][-1]
    assert record["plan"] == PLAN
    assert record["counterexample_route"]["enabled"] is bool(cue)
    if cue:
        assert cue in str(late[1]["messages"][-1]) and cue not in str(control[1]["messages"][-1])
    else:
        assert control[1]["messages"][-1] == late[1]["messages"][-1]
    audit(tmp_path / "late", flags)
    record["counterexample_route"]["focus"] = {"line": 100}
    (tmp_path / "late/draft/handoff.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="route"):
        audit(tmp_path / "late", flags)


def test_late_challenge_excludes_earlier_challenge():
    for other in ("counterexample_plan", "adaptive_counterexample", "phase_only"):
        with pytest.raises(ValueError):
            validate_draft_policy([*FLAGS, "branch_counterexample", other], "grounded_v3", 6)


@pytest.mark.parametrize("keep", [False, True])
def test_repair_catalog_is_independent_of_submission_permissions(tmp_path, keep):
    flags = FLAGS + (["stable_repair"] if keep else [])
    tools, requests, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Check equality", "source": "draft"}),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags)
    assert (tools[-1] == tools[0]) == keep
    if keep:
        assert all(r["tools"] == requests[0]["tools"] for r in requests)
    else:
        assert tools[-1] == {"submit_test"}
    usage = json.loads((tmp_path / "draft/usage.json").read_bytes())
    assert usage["dispatch_count"] == 3
    assert len({r["tools_sha256"] for r in usage["chat_dispatches"]}) == (1 if keep else 2)
    audit(tmp_path, flags)


def test_cached_repair_rejects_lookup_and_retains_draft(tmp_path):
    flags = [*FLAGS, "stable_repair"]
    tools, _, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Check equality", "source": "draft"}),
        ("read_source", {"path": "lib.py"}),
    ], flags=flags)
    assert "read_source" in tools[-1]
    stage = tmp_path / "draft"
    usage = json.loads((stage / "usage.json").read_bytes())
    assert usage["dispatch_count"] == 3
    assert not any(t["tool_actions"].get("read_source") for t in usage["sdk_turns"])
    attempts = json.loads((stage / "screening.json").read_bytes())
    assert len(attempts) == 1
    assert json.loads((stage / "draft-quality.json").read_bytes())["anchor_sha256"] == attempts[0]["sha256"]
    audit(tmp_path, flags)


@pytest.mark.parametrize("line,trigger,cue", [
    ("return x, y", "call pair(x)", "non-default values"),
    ("return x, y", "call parse with mixed indentation", "indentation style"),
    ("if flag: return 1\n+else: return 0", "pick(x)", "constant answer"),
    ("if flag: return 1\n+else: return 0", "check exact boundary", "neighboring input"),
    ("return x >= 1", "some equality", None),
])
def test_distinguishing_choice_only_after_grounded_plan(tmp_path, line, trigger, cue):
    diff = "--- a/lib.py\n+++ b/lib.py\n@@ -1 +1,2 @@\n-old\n+" + line + "\n"
    flags = [*FLAGS, "distinguishing_input", "stable_repair"]
    plan = dict(PLAN, trigger=trigger, behavior="Public result")
    _, requests, _ = run(tmp_path, [
        ("ready_to_write_test", plan),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags, diff=diff)
    assert len(requests) == 2
    message = str(requests[-1]["messages"][-1])
    if cue:
        assert cue in message and cue not in str(requests[0]["messages"])
    else:
        assert "primary reproduction" not in message
    audit(tmp_path, flags)


def test_new_interventions_are_independent_and_versioned():
    both = [*FLAGS, "stable_repair", "distinguishing_input"]
    validate_draft_policy(both, "grounded_v3", 6)
    manifest = prompt_manifest("testing", "matched", writer_interventions=both)
    assert manifest["stable_repair"] and manifest["distinguishing_input"]
    assert "patch_coordinates.py" in manifest["handoff_sha256"]
    for incompatible in ("dynamic_tools", "branch_counterexample", "phase_only"):
        with pytest.raises(ValueError):
            validate_draft_policy([*both, incompatible], "grounded_v3", 6)


def test_stable_repair_audits_drift_and_charged_narrowing(tmp_path):
    flags = [*FLAGS, "stable_repair"]
    tools, _, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("read_source", {"path": "lib.py"}),
        ("submit_test", {"behavior": "Check equality", "source": "draft"}),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags, calls=5)
    assert tools[-2:] == [{"submit_test"}, {"submit_test"}]
    audit(tmp_path, flags)
    f = tmp_path / "draft/usage.json"
    u = json.loads(f.read_bytes())
    u["chat_dispatches"][-1]["tools_sha256"] = "a" * 64
    f.write_text(json.dumps(u))
    with pytest.raises(ValueError, match="catalog"):
        audit(tmp_path, flags)


def test_contrast_draft_is_auditable_and_scoped_to_planned_file(tmp_path):
    flags = [*FLAGS, "contrast_assertions", "stable_repair"]
    patch = "--- a/{0}\n+++ b/{0}\n@@ -1 +1 @@\n-old\n+{1}\n"
    diff = patch.format("elsewhere.py", "return a or b") + "diff --git a/lib.py b/lib.py\n" + patch.format(
        "lib.py", "if x is None: return 0")
    _, requests, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Check equality", "source": "fixed"}),
    ], flags=flags, diff=diff)
    assert len(requests) == 2
    assert "pair that input" in str(requests[0]["messages"])
    assert "pair that input" not in str(requests[-1]["messages"][-1])
    hint = "Distinguish absence"
    message = str(requests[-1]["messages"][-1])
    assert hint in message and hint not in str(requests[0]["messages"])
    assert "each public result" in message and "meaningful primary" not in message
    audit(tmp_path, flags)
    manifest = prompt_manifest("testing", "matched", writer_interventions=flags)
    assert manifest["contrast_assertions"] and "generation/contrast_inputs.py" in manifest["handoff_sha256"]
    with pytest.raises(ValueError):
        validate_draft_policy([*flags, "distinguishing_input"], "grounded_v3", 6)
    path = tmp_path / "draft/handoff.json"
    evidence = json.loads(path.read_bytes())
    evidence["counterexample_route"]["contrasts"]["lib.py"]["line"] += 1
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="public patch"):
        audit(tmp_path, flags)


LOOKUP = ("read_source", {"path": "lib.py"})
READY = ("ready_to_write_test", PLAN)
FIXED = ("submit_test", {"behavior": "Check equality", "source": "fixed"})
BUDGETED = [*FLAGS, "post_plan_lookup", "stable_repair"]


def test_post_plan_lookup_spends_surplus_and_keeps_one_repair(tmp_path):
    flags = [*BUDGETED, "negative_contract"]
    bad = ("submit_test", {"behavior": "Check equality", "source": "bad"})
    tools, requests, record = run(tmp_path, [READY, LOOKUP, bad, FIXED], flags=flags)
    assert record["dispatches"] == 1
    assert len(tools) == 4 and all(t == tools[0] for t in tools)
    instruction = str(requests[1]["messages"][-1])
    assert "ONE lookup" in instruction and "forbidden effect" in instruction and "result shape" in instruction
    assert "No further lookup" in str(requests[2]["messages"][-1])
    audit(tmp_path, flags)
    with pytest.raises(ValueError, match="writing instruction"):
        audit(tmp_path, BUDGETED)


def test_post_plan_lookup_optional_and_never_repeated(tmp_path):
    for i, actions in enumerate(([READY, FIXED], [READY, LOOKUP, LOOKUP, FIXED], [LOOKUP, READY, FIXED])):
        folder = tmp_path / str(i)
        folder.mkdir()
        tools, req, record = run(folder, actions, flags=BUDGETED)
        assert len(tools) == len(actions)
        assert record["status"] == "ready"
        if i == 1:
            assert tools[-1] == {"submit_test"}
        if i == 2:
            assert "No further lookup" in str(req[2]["messages"][-1])
        assert (folder / "draft/screening.json").exists()
        audit(folder, BUDGETED)


def test_late_inactive_batch_gets_submission_without_inventing_plan(tmp_path):
    flags = [*BUDGETED, "negative_contract"]
    tools, requests, record = run(tmp_path, [LOOKUP, LOOKUP, FIXED], flags=flags)
    assert record["status"] == "fallback" and record["plan"] is None
    assert len(tools) == 3
    assert "No further lookup" in str(requests[2]["messages"][-1])
    assert (tmp_path / "draft/screening.json").exists()
    audit(tmp_path, flags)


@pytest.mark.parametrize("other", ["open_writing", "dynamic_tools", "phase_only"])
def test_post_plan_policy_conflicts(other):
    with pytest.raises(ValueError):
        validate_draft_policy([*BUDGETED, other], "grounded_v3", 6)


@pytest.mark.parametrize("second", ["read_source", "submit_test"])
def test_lookup_batch_rejected_before_any_execution(second):
    from evalium.generation.model import BudgetedLLM, DispatchLimitError

    model = SimpleNamespace(_stable_tools=True, _post_plan_lookup=True)
    tools = [SimpleNamespace(name=name) for name in ("read_source", "submit_test")]
    batch = [tools[0], SimpleNamespace(name=second)]
    result = SimpleNamespace(message=SimpleNamespace(tool_calls=batch))
    with pytest.raises(DispatchLimitError, match="inactive_phase_tool"):
        BudgetedLLM._writer_response(model, result, tools)


def test_audit_rejects_injected_lookup_after_submit(tmp_path):
    from evalium.leakage.handoff import verify_handoff
    from evalium.leakage.inventory import _verify_trace

    run(tmp_path, [READY, FIXED], flags=BUDGETED)
    stage = tmp_path / "draft"
    usage = json.loads((stage / "usage.json").read_bytes())
    traces = _verify_trace(stage, usage)
    events = next(iter(traces.values()))
    events.append({"kind": "ActionEvent", "tool_name": "read_source"})
    with pytest.raises(ValueError, match="Out-of-phase"):
        verify_handoff(stage, usage, traces, enabled=True, flags=BUDGETED)


@pytest.mark.parametrize("calls,limit", [(4, 2), (5, 2), (6, 3), (8, 5)])
def test_reserved_lookup_uses_existing_budget_and_audits_patch(tmp_path, calls, limit):
    flags = [*BUDGETED, "contrast_assertions", "negative_contract", "reserve_plan_lookup"]
    bad = ("submit_test", {"behavior": "Check equality", "source": "draft"})
    actions = [LOOKUP] * (limit - 1) + [READY] + [LOOKUP] * (calls - limit - 2) + [bad, FIXED]
    tools, requests, record = run(tmp_path, actions, flags=flags, calls=calls)
    assert record["limit"] == record["dispatches"] == limit
    assert len(tools) == calls
    assert ("Cross-check" in str(requests[limit]["messages"][-1])) == (calls >= 5)
    audit(tmp_path, flags)
    if calls >= 5:
        with pytest.raises(ValueError, match="investigation budget"):
            audit(tmp_path, flags[:-1])


def test_reservation_requires_lookup():
    with pytest.raises(ValueError, match="requires post_plan_lookup"):
        validate_draft_policy([*FLAGS, "reserve_plan_lookup"], "grounded_v3", 6)


def test_oracle_design_only_changes_writing_after_valid_plan(tmp_path):
    from evalium.generation.handoff import writing_instruction
    from evalium.generation.prompts.rendering import handoff_message

    flags = [*FLAGS, "oracle_design"]
    _, requests, record = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Reject strict comparison at equality", "source": "fixed"}),
    ], flags=flags)
    hint = handoff_message("oracle_design").strip()
    assert record["plan"] == PLAN and len(requests) == 2
    assert hint.splitlines()[0] not in str(requests[0]["messages"])
    assert hint in requests[1]["messages"][-1]["content"][0]["text"]
    assert hint not in writing_instruction("ready", FLAGS)
    assert writing_instruction("fallback", flags) == writing_instruction("fallback", FLAGS)
    assert not _draft_quality_errors(tmp_path, [], 4, iterative=True)
    manifest = prompt_manifest("testing", "matched", False, writer_interventions=flags)
    assert manifest["oracle_design"] and manifest["asset_sha256"]["handoff.toml"]
    audit(tmp_path, flags)
    with pytest.raises(ValueError, match="Unverified writing instruction"):
        audit(tmp_path, FLAGS)


@pytest.mark.parametrize("other", ["phase_only", "contrast_assertions", "counterexample_plan"])
def test_oracle_design_requires_single_structured_policy(other):
    with pytest.raises(ValueError):
        validate_draft_policy([*FLAGS, "oracle_design", other], "grounded_v3", 6)
    with pytest.raises(ValueError):
        validate_draft_policy(["oracle_design"], "grounded_v3", 6)


@pytest.mark.parametrize("factors", [
    ["oracle_selection"], ["input_partition"], ["oracle_selection", "input_partition"],
    ["primary_case_first", "input_partition", "oracle_selection"],
])
def test_design_factors_share_investigation_and_compose(tmp_path, factors):
    from evalium.generation.handoff import writing_instruction
    from evalium.generation.prompts.rendering import handoff_message

    flags = [*FLAGS, *factors]
    _, requests, record = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Reject strict comparison at equality", "source": "fixed"}),
    ], flags=flags)
    assert record["plan"] == PLAN and len(requests) == 2
    expected = writing_instruction("ready", FLAGS)
    manifest = prompt_manifest("testing", "matched", False, writer_interventions=flags)
    for factor in ("input_partition", "oracle_selection", "primary_case_first"):
        message = handoff_message(factor)
        assert message.splitlines()[0] not in str(requests[0]["messages"])
        assert manifest.get(factor, False) is (factor in factors)
        if factor in factors:
            expected += "\n" + message
    assert requests[1]["messages"][-1]["content"][0]["text"] == expected
    assert writing_instruction("ready", flags[::-1]) == expected
    assert writing_instruction("fallback", flags) == writing_instruction("fallback", FLAGS)
    audit(tmp_path, flags)
    with pytest.raises(ValueError, match="Unverified writing instruction"):
        audit(tmp_path, flags[:-1])


@pytest.mark.parametrize("factor", ["oracle_selection", "input_partition"])
def test_design_factors_require_plan_without_competing_policy(factor):
    with pytest.raises(ValueError):
        validate_draft_policy([factor], "grounded_v3", 6)
    for other in ("phase_only", "oracle_design", "counterexample_plan", "negative_contract",
                  "contrast_assertions", "distinguishing_input", "adaptive_counterexample", "branch_counterexample"):
        with pytest.raises(ValueError):
            validate_draft_policy([*FLAGS, factor, other], "grounded_v3", 6)

@pytest.mark.parametrize("partial", [[], ["input_partition"], ["oracle_selection"]])
def test_primary_case_first_requires_both_design_factors(partial):
    with pytest.raises(ValueError, match="primary_case_first"):
        validate_draft_policy([*FLAGS, *partial, "primary_case_first"], "grounded_v3", 6)


@pytest.mark.parametrize("rejected", [False, True])
def test_contract_pair_only_changes_writing_and_is_audited(tmp_path, rejected):
    from evalium.generation.handoff import writing_instruction
    from evalium.generation.prompts.rendering import handoff_message

    flags = [*FLAGS, "contract_pair"]
    plan = dict(PLAN, location="../hidden.py") if rejected else PLAN
    attempts = [("ready_to_write_test", plan)] * (2 if rejected else 1)
    _, requests, record = run(tmp_path, [*attempts, FIXED], flags=flags)
    status = "fallback" if rejected else "ready"
    assert record["status"] == status
    policy = handoff_message("contract_pair")
    assert all(policy.splitlines()[0] not in str(r["messages"]) for r in requests[:-1])
    expected = writing_instruction(status, FLAGS) + "\n" + policy
    assert requests[-1]["messages"][-1]["content"][0]["text"] == expected
    assert prompt_manifest("testing", "matched", False, writer_interventions=flags)["contract_pair"]
    audit(tmp_path, flags)
    reason = "Out-of-phase investigation action" if rejected else "Unverified writing instruction"
    with pytest.raises(ValueError, match=reason):
        audit(tmp_path, FLAGS)


def test_contract_pair_is_an_exclusive_phased_policy():
    with pytest.raises(ValueError):
        validate_draft_policy(["contract_pair"], "grounded_v3", 6)
    for other in ("input_partition", "oracle_selection", "phase_only", "oracle_design",
                  "contrast_assertions", "negative_contract", "counterexample_plan"):
        with pytest.raises(ValueError):
            validate_draft_policy([*FLAGS, "contract_pair", other], "grounded_v3", 6)


def test_equivalent_representation_check_is_shared_before_and_after_planning(tmp_path):
    from evalium.generation.handoff import writing_instruction

    flags = [*FLAGS, "contract_pair"]
    _, requests, _ = run(tmp_path, [("ready_to_write_test", PLAN), FIXED], flags=flags)
    assert "equivalent implementation" in str(requests[0]["messages"])
    assert "Retain exact type" in str(requests[0]["messages"])
    for policy in [flags, [*FLAGS, "oracle_selection", "input_partition", "primary_case_first"]]:
        instruction = writing_instruction("ready", policy)
        assert "real public consumer" in instruction
        assert "Do not introduce new infrastructure" in instruction
        assert "all operands without assuming nesting" in instruction
        assert "unless the issue requires an exact one" in writing_instruction("fallback", policy)
    audit(tmp_path, flags)


def test_scoped_oracle_preserves_investigation_and_audits_repair(tmp_path):
    from evalium.generation.prompts.rendering import handoff_message

    flags = [*FLAGS, "contract_pair", "scoped_oracle"]
    with pytest.raises(ValueError, match="contract_pair"):
        validate_draft_policy([*FLAGS, "scoped_oracle"], "grounded_v3", 4)
    validate_draft_policy(flags, "grounded_v3", 4)
    source = r'''class Sample:
    def test_groups(self):
        fixture = "first" + chr(92) + "\nsecond"
        text = "\n".join(render(fixture))
        self.assertIn("second", text)
        self.assertTrue(ok or fallback)
'''
    _, requests, _ = run(tmp_path, [
        ("ready_to_write_test", PLAN),
        ("submit_test", {"behavior": "Verify results", "source": source}), FIXED,
    ], flags=flags)
    cue = handoff_message("scoped_oracle")
    assert cue not in str(requests[0]) and cue in requests[1]["messages"][-1]["content"][0]["text"]
    scope = {"boundary": 3, "join": 5, "alternative": 6}
    for key, line in scope.items():
        assert handoff_message("review_" + key, line=line) in requests[2]["messages"][-1]["content"][0]["text"]
    assert prompt_manifest("testing", "matched", False, writer_interventions=flags)["scoped_oracle"]
    audit(tmp_path, flags)
    with pytest.raises(ValueError):
        audit(tmp_path, flags[:-1])
    record = tmp_path / "draft/draft-quality.json"
    ledger = json.loads(record.read_bytes())
    assert ledger["steps"][0]["oracle_scope"] == scope
    assert not _draft_quality_errors(tmp_path, [], 4, iterative=True, scoped_oracle=True)
    assert _draft_quality_errors(tmp_path, [], 4, iterative=True)
    ledger["steps"][0]["oracle_scope"]["join"] += 1
    record.write_text(json.dumps(ledger))
    assert _draft_quality_errors(tmp_path, [], 4, iterative=True, scoped_oracle=True)


def test_scope_hints_are_bounded_and_never_execute_fixture(tmp_path):
    from evalium.case import sha
    from evalium.generation.oracle_scope import scope_sites

    def inspect(body):
        data = ("class Example:\n    def test_rows(self):\n        " + body).encode()
        (tmp_path / "test.py").write_bytes(data)
        return scope_sites(tmp_path, {"artifact": "test.py", "sha256": sha(data)})

    assert inspect(r'fixture = "secret" + chr(92) + "\nnext"') == {"boundary": 3}
    assert inspect(r'fixture = "secret" + chr(92) + chr(92) + "\nnext"') == {}
    assert inspect(r'fixture = "first" + unknown() + "\nnext"') == {}
    assert inspect('assert "a" in ",".join(rows)') == {"join": 3}
    assert inspect('self.assertEqual(",".join(rows), "a,b")') == {}
    assert inspect("assert a or b") == {"alternative": 3}
    assert inspect("assert a and b") == {}
    assert inspect("broken(") == {}
    with pytest.raises(ValueError, match="digest"):
        scope_sites(tmp_path, {"artifact": "test.py", "sha256": "bad"})
