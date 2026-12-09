import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evalium import cohort_screen as cs
from evalium.sampling import prior_instances, write_once


def test_replay_and_privileged_columns(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows = [{"instance_id": str(i), "repo": "r", "problem_statement": "public " + str(i),
             "test_patch": "developer secret", "patch": "gold secret"} for i in range(6)]
    dataset = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(rows), dataset)
    sample = cs.select_cohort(rows, {"r": 3}, "seed", {"0"})
    sample.update(dataset_revision=cs.DATASET_REVISION, dataset_sha256=cs.VERIFIED_PARQUET_SHA256,
                  exclusions=dict(development_cases=["0"], historical_pattern_sources=[], additional_ids=[], prior_manifests=[]))
    path = tmp_path / "sample.json"
    write_once(path, sample)
    with patch.object(cs, "fetch", return_value=dataset), patch.object(pq, "read_table", wraps=pq.read_table) as reads:
        packet = cs.prepare(path, tmp_path, 1)
        assert [c.kwargs["columns"] for c in reads.call_args_list] == [
            ["instance_id", "repo"], ["instance_id", "problem_statement"]]
        assert len(packet["panel_instances"]) == 1 and set(packet["panel_instances"]) <= set(sample["instances"])
        assert "secret" not in json.dumps(packet)
        assert packet == cs.prepare(path, tmp_path, 1)
        sample["instances"][0] = "0"
        path.write_text(json.dumps(sample))
        with pytest.raises(ValueError, match="replay"):
            cs.prepare(path, tmp_path, 1)


def test_development_design_and_panel_are_supported_priors(tmp_path):
    for name, data in [("design.json", {"cases": [{"instance": "old"}]}), ("panel.json", {"instance": "old"})]:
        path = tmp_path / name
        write_once(path, data)
        assert prior_instances(path)["instances"] == ["old"]


def test_secondary_filter_preserves_primary_and_rejects_foreign_evidence():
    packet = {"selection_sha256": "abc", "instances": ["a","b"], "panel_instances": ["a"],
              "issues": {"a": "x = f(1)\nassert x == 2", "b": "underspecified"}}
    sheet = cs.ballot(packet, "digest", "reviewer")
    sheet["ratings"]["a"] = dict(label="ready_test", trigger="f(1)", check="assert x == 2", reason="Direct test.")
    out = cs.finalize(packet, "digest", sheet)
    assert out["instances"] == ["a", "b"] and out["ready_test"] == ["a"] and out["unresolved"] == ["b"]
    assert out["requires_synthesis"] == [] and out["screening_status"] == "has_unresolved"
    with pytest.raises(ValueError, match="packet"):
        cs.finalize(packet, "new digest", sheet)
    sheet["ratings"]["b"] = sheet["ratings"]["a"]
    with pytest.raises(ValueError, match="verbatim"):
        cs.finalize(packet, "digest", sheet)


def test_optional_reviewer_invalid_or_unavailable_remains_assigned(tmp_path):
    from evalium.generation import runtime
    from evalium.generation import model
    from evalium.provider import Provider
    from pydantic import SecretStr
    from unittest.mock import Mock

    provider = Provider("fixture", SecretStr("offline"), {"unit": "token", "prompt": 0, "completion": 0})
    llm = Mock()
    good = json.dumps(dict(label="no_example", trigger="", check="", reason="Only prose."))
    def reply(text):
        return SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(text=text)]))
    llm.generate.side_effect = [reply(good), reply("bad"), RuntimeError("provider unavailable")]
    p = {"rubric": cs.RUBRIC, "instances": ["a","b","c"], "issues": {"a": "one", "b": "two", "c": "three"}}
    opts = SimpleNamespace(model="fixture", secrets_file=None, budget_usd=0, output=tmp_path/"scores")
    with (patch.object(Provider, "load", return_value=provider), patch.object(runtime, "create_model", return_value=llm),
          patch.object(model, "save_model_usage")):
        cs.suggest(p, "digest", opts)
        with pytest.raises(FileExistsError):
            cs.suggest(p, "digest", opts)
    assert llm.generate.call_count == 3
    scores = cs.read(opts.output/"ballot.json")["ratings"]
    assert [scores[i]["label"] for i in p["instances"]] == ["no_example","uncertain","uncertain"]


def test_verify_plan_rejects_removing_a_hard_case(tmp_path, monkeypatch):
    import sys
    packet = tmp_path / "packet.json"
    write_once(packet, {"version": 1, "rubric": cs.RUBRIC, "instances": ["a", "b"], "panel_instances": ["a"]})
    plan = tmp_path / "plan.toml"
    dest = tmp_path / "checked.json"
    base = 'version=1\n[[models]]\nmodel="fixture"\nlabel="model"\nbudget_usd=1\n'
    argv = ["screen", "verify-plan", str(packet), str(plan), "--output", str(dest)]
    monkeypatch.setattr(sys, "argv", argv)
    plan.write_text('instances=["a"]\n' + base)
    with pytest.raises(SystemExit):
        cs.main()
    plan.write_text('instances=["a","b"]\n' + base)
    monkeypatch.setattr(sys, "argv", [*argv, "--require-panels"])
    with pytest.raises(SystemExit):
        cs.main()
    monkeypatch.setattr(sys, "argv", argv)
    cs.main()
    assert cs.read(dest)["missing_panels"] == ["a"]
