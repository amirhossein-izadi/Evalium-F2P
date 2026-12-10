"""Replay each selected calibration test against both value substitutions, without an LLM."""
import argparse
import json
from pathlib import Path

from calibrate import CHECKS, INSTANCE, wrong_value
from evalium.case import sha
from evalium.discrimination.outcomes import outcome
from evalium.results import write_json
from evalium.verified import load_public, prepare_verified


def replay(cache, directory):
    summary = json.loads((directory / "calibration.json").read_text())
    row, = load_public(cache, [INSTANCE])
    cases = {}
    with prepare_verified(cache, row, policy="cached") as (_, sandbox, _):
        if (summary["instance"], summary["image"]) != (INSTANCE, sandbox.image):
            raise ValueError("The selected tests must be replayed against the calibration image")
        for operation in CHECKS:
            with wrong_value(sandbox, operation) as variant:
                for case in summary["cases"]:
                    by_arm = cases.setdefault(case["missing"] or "complete", {})
                    for arm, selected in case["arms"].items():
                        source = selected["source"].encode()
                        if sha(source) != selected["selected_sha256"]:
                            raise ValueError("Calibration source digest mismatch")
                        observations = [variant.observe("head", source) for _ in range(3)]
                        by_arm.setdefault(arm, {})[operation] = {
                            "outcome": outcome(observations, observations[0].get("test")),
                            "observations": observations,
                        }
    write_json(directory / "retention.json", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    args = parser.parse_args()
    replay(args.cache, args.calibration)
