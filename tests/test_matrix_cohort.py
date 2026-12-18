"""Matrix cohorts use the Verified worker and its durable dispatch boundary."""
import json
from unittest.mock import patch

import pytest

from evalium.cli import build_parser, run_command

STUDY = """
version = 2
instances = ["pr-1", "pr-2"]
counterbalance = true
[[models]]
label = "default"
model = "gpt-4o-mini"
budget_usd = 0.25
[matrix]
calls_per_stage = 4
[[matrix.reuse_common_stages]]
members = ["A", "B"]
through = "draft"
[[matrix.variants]]
label = "A"
writer_profile = "phased-v1"
[[matrix.variants]]
label = "B"
writer_profile = "planned-joint-repair-v1"
[[matrix.variants]]
label = "C"
writer_profile = "phased-v1"
"""


def cli(tmp_path, *opts, study=STUDY):
    path = tmp_path / "study.toml"
    path.write_text(study)
    parser = build_parser()
    args = parser.parse_args(["--cache", str(tmp_path), "--output", str(tmp_path / "out"),
                              "matrix", str(path), *opts])
    return run_command(args, parser)


def test_matrix_explain_offline(tmp_path, capsys):
    with patch("evalium.models.provider.Provider.load") as load:
        assert cli(tmp_path, "--explain") == 0
    assert not load.called and not (tmp_path / "out").exists()
    spec = json.loads(capsys.readouterr().out)
    assert spec["dispatch_ceiling"] == {"default": 48}
    assert spec["paths"]["pr-1"]["B"]["draft"] == "A"
    assert spec["paths"]["pr-1"]["C"]["draft"] == "C"
    assert spec["paths"]["pr-2"]["A"]["draft"] == "B"


def mock_cohort(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from litellm import ModelResponse
    from pydantic import SecretStr
    from evalium.models.provider import Provider
    from evalium.orchestration import verified
    from test_design_comparison import PLAN, submit

    repo = tmp_path / "source"
    repo.mkdir()
    (repo / "lib.py").write_text("def entry(x): return x >= 1")
    (repo / "tests").mkdir()
    (repo / "tests/test_lib.py").write_text("def test_example(): pass")
    rows = [{"instance_id": name, "base_commit": "base", "patch": "diff"} for name in ("pr-1", "pr-2")]
    calls, screens = [], []

    def prepare(cache, row, *args, **kwargs):
        case = SimpleNamespace(base=repo, head=repo, patch="diff", instance=SimpleNamespace(
            instance_id=row["instance_id"], issue="Allow equality", context=["lib.py"]))

        def verify(data, repeats):
            screens.append(data)
            observations = [dict(revision=side, test="t", status="assertion_failure" if side=="base" else "passed")
                            for side in ("base", "head") for _ in range(repeats)]
            return dict(behavioral_candidate=True, stable_flip=True, observations=observations)

        sandbox = SimpleNamespace(case=case, changed={}, verify=verify, provisioning={}, image="sha256:" + "1"*64,
                                  observe=lambda side, *_: {"revision": side, "status": "passed"})
        return nullcontext(("fixture", sandbox, [{"runner": "fixture"}]))

    def score(sandbox, model, directory, provenance, arms, histories, **kw):
        assert histories["guided"][0]["behavioral_candidate"]
        return [{"arm": "guided", "status": "evaluated", "p2p": True, "behavioral_candidate": True}]

    ready = ("ready_to_write_test", PLAN)
    done = ("finish", {"message": "done"})
    actions = [ready, submit("one"), done, done, ready, submit("two"), done,
               ready, submit("three"), done, ready, submit("four"), done, done]

    async def answer(**request):
        name, fields = actions[len(calls)]
        calls.append(name)
        tool = dict(id=f"call{len(calls)}", type="function", function=dict(name=name, arguments=json.dumps(fields)))
        return ModelResponse(id=f"fixture{len(calls)}", choices=[dict(message=dict(role="assistant", content=None,
            tool_calls=[tool]), finish_reason="tool_calls")], usage=dict(prompt_tokens=55, completion_tokens=12))

    monkeypatch.setattr(verified, "load_public", lambda *_: rows)
    monkeypatch.setattr(verified, "require_swebench", lambda: None)
    monkeypatch.setattr(verified, "prepare_verified", prepare)
    monkeypatch.setattr("evalium.benchmark.score_forks", score)
    monkeypatch.setattr("openhands.sdk.llm.llm.litellm_acompletion", answer)
    provider = Provider("gpt-4o-mini", SecretStr("fixture"), dict(unit="token", prompt=0, completion=0))
    monkeypatch.setattr(Provider, "load", lambda *a, **k: provider)
    return calls, screens


def test_execute_and_resume_real_matrix_in_verified_loop(tmp_path, monkeypatch):
    calls, screens = mock_cohort(tmp_path, monkeypatch)
    assert cli(tmp_path, "--execute") == 0
    root = tmp_path / "out"
    data = json.loads((root / "summary.json").read_bytes())
    totals = data["completed_usage"]
    assert totals["physical_dispatches"] == len(calls) == 14
    assert totals["logical_dispatches"] == 18
    assert totals["prompt_tokens"] == 14 * 55 and totals["completion_tokens"] == 14 * 12
    assert len(screens) == 4
    assert data["delivered_by_arm"] == {"A/guided": 2, "B/guided": 2, "C/guided": 2}
    assert cli(tmp_path, "--execute", "--resume") == 0
    assert json.loads((root / "summary.json").read_bytes()) == data
    with pytest.raises(SystemExit):
        cli(tmp_path, "--execute", "--resume", study=STUDY.replace('through = "draft"', 'through = "plan"'))
    assert len(calls) == 14


def test_reservation_rejected_before_first_call(tmp_path, monkeypatch):
    from evalium.models.provider import Provider
    from pydantic import SecretStr

    calls, _ = mock_cohort(tmp_path, monkeypatch)
    p = Provider("gpt-4o-mini", SecretStr("test"), dict(unit="token", prompt=0, completion=0, request=.01))
    monkeypatch.setattr(Provider, "load", lambda *a, **k: p)
    with pytest.raises(SystemExit):
        cli(tmp_path, "--execute")
    assert not calls and not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", [
    ("pr-1", "../pr-1"), ("pr-2", "pr-1"), ("default", "other"), ("0.25", "-1"),
])
def test_bad_definition_is_rejected_offline(tmp_path, change):
    with pytest.raises(SystemExit):
        cli(tmp_path, "--explain", study=STUDY.replace(*change))
    assert not (tmp_path / "out").exists()


def test_unpaid_matrix_restart_archives_partial_tree(tmp_path):
    from evalium.orchestration.cohort import recovery_record

    case = tmp_path / "pr-1"
    (case / "variants/A/draft").mkdir(parents=True)
    for artifact in ("comparison.json", "comparison-manifest.json"):
        (case / artifact).write_text("{}")
    state = dict(instance="pr-1", phase="paired_generation", model_dispatch="pending", runs=[])
    (case / "result.json").write_text(json.dumps(state))
    assert recovery_record(case, ["A/guided", "B/guided"]) is None
    archived = case / "restarts/generation-1"
    for name in ("variants/A/draft", "comparison.json", "comparison-manifest.json"):
        assert not (case / name).exists() and (archived / name).exists()


def test_resume_does_not_reroll_uncertain_paid_branch(tmp_path):
    from evalium.orchestration.cohort import recovery_record

    case = tmp_path / "pr-1"
    (case / "variants/A/draft").mkdir(parents=True)
    state = dict(instance="pr-1", phase="paired_generation", model_dispatch="started", runs=[])
    (case / "result.json").write_text(json.dumps(state))
    assert recovery_record(case, ["A/guided", "B/guided"])["status"] == "interrupted_generation"
    assert (case / "variants/A/draft").exists()


def test_count_only_new_calls_and_keep_known_reads_when_writes_missing(tmp_path):
    from evalium.artifacts import write_json
    from evalium.generation.pipeline.accounting import record_stage
    from evalium.results.matrix import _branch

    prices = dict(unit="token", prompt=.001, completion=.002, input_cache_read=.0001)
    stage = tmp_path / "draft"
    stage.mkdir()
    calls = [dict(prompt_tokens=n, completion_tokens=1, cache_read_tokens=n//2, cache_write_tokens=0)
             for n in (100, 10)]
    usage = dict(catalog_pricing=prices, dispatch_count=2, dispatch_limit=3, usage_complete=True,
                 usage_profile=dict(cache_breakdown_complete=False, cache_read_measured_calls=2),
                 calls=calls, reported_token_totals={k: sum(c[k] for c in calls) for k in calls[0]})
    write_json(stage / "usage.json", usage)
    entry = {"status": "generated"}
    receipt = dict(physical_dispatches=0, logical_dispatches=0)
    record_stage(stage, receipt, entry, 1)
    metrics = _branch(tmp_path, entry, prices)
    assert metrics["cache_read_tokens"] == 5
    assert metrics["prompt_tokens"] == 10 and metrics["completion_tokens"] == 1
    assert metrics["cache_write_tokens"] is metrics["uncached_input_tokens"] is metrics["estimated_cost_usd"] is None
    assert metrics["estimated_cost_usd_without_cache_discount"] == pytest.approx(.012)
    with pytest.raises(ValueError, match="Unverified"):
        _branch(tmp_path, entry, dict(prices, prompt=0))
