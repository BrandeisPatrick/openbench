"""Recompute all published grader comparisons locally, without private data."""

import argparse
from pathlib import Path

from . import reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Create a fresh directory with the computed tables"
    )
    args = parser.parse_args()
    n = reports.generate(args.export) if args.export else reports.verify()
    print(
        "OpenR1, published contrasts, idealized selectors and Opus replay verified.", n, "tables."
    )


if __name__ == "__main__":
    main()
