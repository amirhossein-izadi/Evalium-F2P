"""Summarize an official frozen study, retaining assigned but unmeasured PRs."""
import argparse
import json
from pathlib import Path

from evalium.paired_discrimination import compare_experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("verified.toml"))
    parser.add_argument("--model-label", default="deepseek")
    parser.add_argument("--arms", nargs=2, default=("guided", "judge"), metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    print(json.dumps(compare_experiment(args.experiment, args.plan, args.model_label, args.arms), indent=2))
