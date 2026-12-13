import json
from unittest.mock import patch

import pytest

from evalium import sampling
from evalium.case import sha
from evalium.experiment import load_experiment
from evalium.experiment.preparation import collect_history, prepare_cohort


def test_history_preserves_assignment_only_and_does_not_import_private_data(tmp_path):
    (tmp_path / "selection.json").write_text('{"instances":["assigned","both"]}')
    (tmp_path / "result.json").write_text('[{"unrecognized":1},{"pr":"both","text":"sensitive"}]')
    (tmp_path / "design.json").write_text('{"cases":[{"instance":"dev"}]}')
    (tmp_path / "panel.json").write_text('{"instance":"panel"}')
    (tmp_path / "freeze.json").write_text('[{"instance":"both"}]')
    (tmp_path / "workspace").mkdir()
    (tmp_path / "workspace/history.json").write_text('{"instances":["untrusted"]}')
    result = collect_history([tmp_path])
    assert result["evidence"] == {"assigned": ["assigned"], "both": ["assigned", "frozen", "result_record"],
                                  "dev": ["assigned"], "panel": ["panel"]}
    assert len(result["unattributed_records"]) == 1
    assert "sensitive" not in json.dumps(result)
    assert result == collect_history([tmp_path])


def test_unverifiable_priors_do_not_silently_allow_resampling(tmp_path):
    with pytest.raises(ValueError, match="No prior"):
        collect_history([tmp_path])
    (tmp_path / "history.json").write_text("{")
    with pytest.raises(ValueError, match="Invalid archive"):
        collect_history([tmp_path])
    (tmp_path / "selection.json").symlink_to(tmp_path / "history.json")
    (tmp_path / "history.json").write_text('{"instances":["old"]}')
    with pytest.raises(ValueError, match="Cannot verify"):
        collect_history([tmp_path])


def test_preparation_excludes_assigned_prs_and_replays_plan_before_publication(tmp_path):
    import tomllib
    from importlib.resources import files

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (tmp_path / "history.json").write_text('{"instances":["reserved"]}')
    data = tmp_path / "data"
    patterns = tomllib.loads(files("evalium.generation.prompts").joinpath("bug_patterns.toml").read_text())
    ids = {row["source"] for row in patterns["patterns"]} | set(sampling.available_cases())
    pq.write_table(pa.Table.from_pylist([
        dict(repo="repo", instance_id=pr, problem_statement="issue", test_patch="sensitive")
        for pr in ids | {"reserved", "new"}
    ]), data)
    template = tmp_path / "template.toml"
    template.write_text('version = 1\ninstances = ["old"]\n[[models]]\nlabel="writer"\nmodel="m"\nbudget_usd=1.0\n')
    out = tmp_path / "cohort"
    options = dict(archives=[tmp_path], priors=[], template=template, quotas=["repo=1"], seed="s",
                   jobs=3, panel_per_repo=1)
    with patch("evalium.sampling.fetch", return_value=data), patch("evalium.cohort_screen.fetch", return_value=data):
        with pytest.raises(ValueError, match="jobs"):
            prepare_cohort(out, tmp_path, **{**options, "jobs": 0})
        assert not out.exists()
        report = prepare_cohort(out, tmp_path, **options)
        assert report["status"] == "candidate_only"
        assert load_experiment(out / "plan.toml")[0].instances == ["new"]
        assert json.loads((out / "screening.json").read_bytes())["panel_instances"] == ["new"]
        for name, digest in report["sha256"].items():
            assert sha((out / name).read_bytes()) == digest
            assert b"sensitive" not in (out / name).read_bytes()
        with pytest.raises(FileExistsError):
            prepare_cohort(out, tmp_path, **options)
