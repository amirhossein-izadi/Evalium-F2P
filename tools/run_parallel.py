"""Run the existing experiment pipeline with independent PR processes."""

import argparse
from functools import partial
from pathlib import Path

from evalium.experiment import run_experiment
from evalium.experiment.parallel import parallel_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--secrets-file", type=Path)
    parser.add_argument("--image-pins", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    schedule = partial(parallel_rows, jobs=args.jobs) if args.jobs > 1 else None
    return run_experiment(args.manifest, args.output, args.cache, args.secrets_file, args.resume,
                          schedule=schedule, seed_pins=args.image_pins, jobs=args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
