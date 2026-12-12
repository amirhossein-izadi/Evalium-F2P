"""Replay one developer test set without changing historical experiment scores."""

import argparse
from pathlib import Path

from evalium.developer_backfill import backfill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("instance")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = backfill(args.experiment, args.instance, args.cache, args.output)
    print(result["scope"], args.instance, result["comparison"]["status"])


if __name__ == "__main__":
    main()
