import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.benchmark import generation_arms
from evalium.leakage.inventory import _draft_quality_errors
from evalium.provider import Provider

FLAGS = ["draft_quality", "failure_repair", "iterative_repair"]


@pytest.mark.parametrize("explore", [False, True])
def test_lookup_spends_draft_budget_but_preserves_submission_and_repair(tmp_path, explore):
    (tmp_path / "lib.py").write_text("def public_entry(): pass")
    sent = []

    def answer(**request):
        tools = {tool["function"]["name"] for tool in request["tools"]}
        if not sent and explore:
            assert "read_source" in tools
            name, args = "read_source", {"path": "lib.py"}
        else:
            assert tools == {"submit_test"}
            if explore:
                assert "public_entry" in str(request["messages"])
            name = "submit_test"
            args = {"behavior": "check an issue", "source": "fixed" if name in sent else "draft"}
        sent.append(name)
        action = dict(id=f"call{len(sent)}", type="function", function=dict(name=name, arguments=json.dumps(args)))
        return ModelResponse(id="fixture", choices=[dict(message=dict(role="assistant", content=None,
                             tool_calls=[action]), finish_reason="tool_calls")],
                             usage=dict(prompt_tokens=40, completion_tokens=10))

    def verify(data, repeats):
        valid = data == b"fixed"
        rows = [dict(revision=side, test="t", status="assertion_failure" if valid and side=="base" else "passed")
                for side in ("base", "head") for _ in range(repeats)]
        return dict(behavioral_candidate=valid, stable_flip=valid, observations=rows)

    case = SimpleNamespace(base=tmp_path, head=tmp_path, patch="diff",
                           instance=SimpleNamespace(issue="Validate", context=["lib.py"]))
    box = SimpleNamespace(case=case, changed={}, verify=verify)
    with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answer):
        generate_pair(box, Provider("gpt-4o-mini", SecretStr("fixture"), {}), tmp_path, arms=(),
                      refinement_protocol="matched", direct_draft=True, dispatch_limit=3,
                      draft_dispatch_limit=3, writer_interventions=FLAGS + (["explore_draft"] if explore else []))
    assert sent == (["read_source"] if explore else []) + ["submit_test", "submit_test"]
    usage = json.loads((tmp_path / "draft/usage.json").read_bytes())
    assert usage["dispatch_count"] == len(sent) <= usage["dispatch_limit"] == 3
    assert not _draft_quality_errors(tmp_path, [], 3, iterative=True)


def test_explore_requires_a_budgeted_repair_protocol():
    with pytest.raises(ValueError, match="iterative_repair"):
        generation_arms(writer_interventions=["explore_draft"])
