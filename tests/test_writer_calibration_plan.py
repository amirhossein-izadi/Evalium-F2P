import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evalium.case import sha
from evalium.experiment import WriterSettings, load_experiment, run_experiment
from evalium.leakage.inventory import _shared_repair_errors


PLANS = Path(__file__).resolve().parents[1] / "experiments/writer-calibration"


class CalibrationPolicyTests(unittest.TestCase):
    def test_pinned_cohorts_share_one_two_dollar_envelope(self):
        plans = {}
        for name in ("django-off", "django-wide", "sympy"):
            plan, panels, manifest = load_experiment(PLANS / (name + ".toml"))
            self.assertEqual(manifest["protocol_revision"], 9)
            self.assertEqual(bool(panels), name == "sympy")
            plans[name] = plan
        self.assertEqual(sum(p.models[0].budget_usd for p in plans.values()), 2.0)
        self.assertEqual(plans["django-off"].instances, plans["django-wide"].instances)
        self.assertEqual(plans["sympy"].refinement_protocol, "repair_probe")
        self.assertEqual(WriterSettings(writer_thinking="default").output_cap, "catalog")
        old, _, manifest = load_experiment(PLANS.parent / "coverage-pilot/probe-dev.toml")
        self.assertEqual(manifest["protocol_revision"], 8)
        self.assertIsNone(old.models[0].writer_settings)

    def test_verified_gate_rejects_expensive_policy_before_any_generation(self):
        provider = Mock()
        provider.runtime_settings.return_value = {"writer_thinking": "disabled", "input_cap": 32768,
                                                  "output_cap": 1800, "reasoning_effort": None}
        provider.reserved_dispatch_cost_usd.return_value = 0.81
        with TemporaryDirectory() as tmp, patch("evalium.provider.Provider.load", return_value=provider) as load, \
                patch("evalium.verified.load_public", return_value=[{"instance_id": "sympy__sympy-24661"}]), \
                patch("evalium.verified.evaluate_instance") as generate:
            with self.assertRaisesRegex(ValueError, "reservation requires"):
                run_experiment(PLANS / "sympy.toml", Path(tmp) / "run", Path(tmp), None, False)
            self.assertEqual(load.call_args.kwargs["writer_settings"],
                             {"input_cap": 32768, "output_cap": 1800, "writer_thinking": "disabled",
                              "effort": "default"})
            provider.reserved_dispatch_cost_usd.assert_called_once_with(24)
            generate.assert_not_called()

    def test_audit_checks_actual_fork_bytes(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            draft, branch = case / "draft", case / "guided"
            draft.mkdir()
            branch.mkdir()
            digest = sha(b"source")
            history = [{"sha256": digest, "artifact": "candidate.py"}]
            for stage in (draft, branch):
                (stage / "candidate.py").write_bytes(b"source")
                (stage / "screening.json").write_text(json.dumps(history))
            record = {"initial_sha256": digest, "repair_sha256": None, "anchor_sha256": digest,
                      "draft_dispatches": 1, "repair_dispatches": 0, "dispatch_limit": 6}
            raw = json.dumps(record).encode()
            (draft / "shared-repair.json").write_bytes(raw)
            (draft / "usage.json").write_text('{"dispatch_count":1}')
            (branch / "protocol.json").write_text(json.dumps({"draft_sha256": digest, "shared_repair_sha256": sha(raw)}))
            self.assertEqual(_shared_repair_errors(case, ["guided"], 6), [])
            (branch / "candidate.py").write_bytes(b"different candidate")
            self.assertTrue(_shared_repair_errors(case, ["guided"], 6))
