from dataclasses import replace
import subprocess
from unittest.mock import patch

import pytest

from evalium.case import Case, INSTANCE, Instance
from evalium.experiment.manifest import Experiment
from evalium.sandbox import Sandbox, configure_deadline, replay_deadline


def box(tmp_path):
    case = Case(Instance.load(INSTANCE), tmp_path, tmp_path, tmp_path, "")
    with patch("subprocess.check_output", return_value="image"):
        return Sandbox(case, "image")


def test_case_deadline_inherits_and_does_not_hide_cleanup_timeout(tmp_path):
    sandbox = box(tmp_path)
    configure_deadline(sandbox, 97)
    assert replace(sandbox.case, head=tmp_path).sandbox_timeout_seconds == 97
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 97)) as run:
        obs = sandbox.observe("base", b"", "panel")
    assert obs["status"] == "timeout" and obs["operation"] == "panel"
    assert obs["timeout_seconds"] == 97 and obs["cleanup"] == "unconfirmed"
    assert [c.kwargs["timeout"] for c in run.call_args_list] == [97, 15]


def test_old_reports_use_sixty_and_mixed_replay_is_rejected(tmp_path):
    sandbox = box(tmp_path)
    replay_deadline(sandbox, [{}, {"sandbox_timeout_seconds": 60}])
    assert sandbox.case.sandbox_timeout_seconds == 60
    with pytest.raises(ValueError, match="different sandbox"):
        replay_deadline(sandbox, [{}, {"sandbox_timeout_seconds": 91}])
    replay_deadline(sandbox, [{"sandbox_timeout_seconds": 91}])
    assert sandbox.case.sandbox_timeout_seconds == 91


@pytest.mark.parametrize("value", [True, 0, -1, 0.5, "90"])
def test_invalid_execution_deadline_rejected(value):
    plan = dict(version=1, instances=["test"], models=[dict(label="a", model="a", budget_usd=1)])
    assert Experiment(**plan, sandbox_timeout_seconds=90).sandbox_timeout_seconds == 90
    with pytest.raises(ValueError, match="sandbox_timeout_seconds"):
        Experiment(**plan, sandbox_timeout_seconds=value)
