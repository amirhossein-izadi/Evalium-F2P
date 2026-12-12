"""Post-freeze reviewer diagnostic. Never modifies existing scores."""

import argparse
import json
from pathlib import Path

from evalium.discrimination.calibration import audit_panel_votes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("ballot", type=Path)
    parser.add_argument("panel_report", type=Path)
    args = parser.parse_args()
    result = audit_panel_votes(args.experiment, args.ballot, args.panel_report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
