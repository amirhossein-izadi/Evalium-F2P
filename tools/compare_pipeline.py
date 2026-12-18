"""Capture offline behavioral results for comparison across source trees.

Run from the checkout with PYTHONPATH pointing to the source under test.
Read historical manifests without executing them. Model responses are synthetic.
"""
import json
import re
from itertools import combinations, product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import get_args
from unittest.mock import patch

import evalium
from evalium.agent import generate_pair
from evalium.benchmark import generation_arms, run_paired
from evalium.experiment.manifest import load_experiment
from evalium.generation.interventions import WriterIntervention, validate_draft_policy


class ReachedWriter(Exception):
    pass


def observe(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except ValueError as error:
        return str(error)
    except ReachedWriter:
        return "accepted"


def validation():
    options = get_args(WriterIntervention)
    cases = [(), *((name,) for name in options), *combinations(options, 2)]
    base = ("draft_quality", "failure_repair", "iterative_repair", "progress_repair", "phased_draft")
    cases.extend(base + (name,) for name in options if name not in base)
    cases.extend([base, base + ("input_partition", "oracle_selection", "primary_case_first"),
                  base + ("contract_pair", "scoped_oracle"),
                  base + ("observable_repair", "joint_repair", "adaptive_joint_repair", "branch_repair")])
    results = []
    with patch.object(Path, "mkdir", side_effect=ReachedWriter):
        for flags, protocol in product(cases, ("legacy", "matched", "hardening", "repair_probe")):
            arms = observe(generation_arms, writer_interventions=flags, refinement_protocol=protocol,
                           judge=protocol == "hardening")
            trial = observe(generate_pair, None, None, Path("unused"), writer_interventions=flags,
                            arms=arms if isinstance(arms, list) else ("baseline", "guided"),
                            refinement_protocol=protocol, direct_draft=protocol != "legacy")
            results.append([flags, protocol, arms, trial, observe(validate_draft_policy, flags, "grounded_v3", 4)])
    return results


def arm_orders():
    cases = [
        ("matched", False, []), ("matched", False, ["paired_refinement"]),
        ("matched", False, ["paired_focus"]), ("legacy", False, ["coverage_context"]),
        ("historical", True, []),
        ("hardening", True, ["hardening_v2", "adaptive_hardening", "contract_hardening", "paired_hardening"]),
        ("hardening", False, ["hardening_v2", "adaptive_hardening", "writer_hardening"]),
    ]
    rows = []
    for (protocol, judge, flags), reverse in product(cases, (False, True)):
        with patch("evalium.agent.generate_pair", return_value={}) as generate, \
                patch("evalium.benchmark.score_forks") as score:
            run_paired(None, None, None, None, refinement_protocol=protocol, judge=judge,
                       writer_interventions=flags, reverse_guided=reverse)
            rows.append([protocol, flags, reverse, generate.call_args.args[3], score.call_args.args[4],
                         score.call_args.kwargs["refinement_order"]])
    return rows


def historical_manifests():
    root = Path(evalium.__file__).resolve().parents[2]
    results = {}
    for path in sorted((root / "experiments").rglob("*.toml")):
        _, _, manifest = load_experiment(path)
        prompts = manifest.pop("prompts")
        # Compare effective settings, prompts and tool definitions. Source digests
        # identify the implementation and must change when that source changes.
        results[str(path.relative_to(root))] = {
            "experiment": manifest,
            "prompts": {k: v for k, v in prompts.items()
                        if not k.endswith("_sha256") or k in {"asset_sha256", "writer_tool_sha256"}},
        }
    return results


def conversations():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from test_phased_draft import FLAGS, PLAN, audit, run

    records = []
    for options in ([], ["dynamic_tools"], ["contract_pair"], ["contract_pair", "scoped_oracle"],
                    ["input_partition", "oracle_selection", "primary_case_first"]):
        for reject in (False, True):
            plan = dict(PLAN, location="../bad.py") if reject else PLAN
            actions = [("ready_to_write_test", plan)] * (2 if reject else 1)
            actions.extend(("submit_test", dict(behavior="Check equality", source=body))
                           for body in ("draft", "fixed"))
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                _, requests, handoff = run(root, actions, flags=FLAGS + options)
                assert handoff["status"] == ("fallback" if reject else "ready")
                assert len(requests) == len(actions)
                audit(root, FLAGS + options)
                usage = json.loads((root / "draft/usage.json").read_text())
                assert usage["dispatch_count"] == len(actions)
                records.append({
                    "options": options, "status": handoff["status"], "plan": handoff["plan"],
                    "requests": [{k: r.get(k) for k in ("messages", "tools", "tool_choice")} for r in requests],
                    "repair": json.loads((root / "draft/draft-quality.json").read_text()),
                    "usage": {key: usage[key] for key in (
                        "dispatch_limit", "dispatch_count", "reported_token_totals", "usage_complete",
                        "blocked_reason", "reasoning_effort", "writer_thinking", "input_token_limit_per_call",
                        "output_token_limit_per_call", "estimated_cost_usd_without_cache_discount",
                    )},
                    "screens": json.loads((root / "draft/screening.json").read_text()),
                })
    return records


if __name__ == "__main__":
    print("source:", evalium.__file__)
    data = {"validation": validation(), "conversations": conversations(), "orders": arm_orders(),
            "manifests": historical_manifests()}
    print({k: len(v) for k, v in data.items()})
    # Mask only the wall clock inserted by the SDK in its system message.
    payload = json.dumps(data, sort_keys=True, indent=1)
    payload = re.sub(r"(The current date and time is: )\d{4}-\d\d-\d\dT\d\d:\d\d", r"\1<clock>", payload)
    Path(sys.argv[1]).write_text(payload + "\n")
