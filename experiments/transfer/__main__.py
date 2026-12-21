"""Reproduce the two frozen acquisitions in order on a prepared GPU. Dry by default."""

import argparse
import subprocess
import sys
from pathlib import Path

from .items import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "runs")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true", help="Download weights and run inference")
    actions.add_argument(
        "--verify", action="store_true", help="Check both private archives locally"
    )
    args = parser.parse_args()
    mode = ["--run"] if args.run else ["--verify"] if args.verify else []
    for study in ("run", "order"):
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                f"experiments.transfer.{study}",
                "--out",
                str(args.out.resolve()),
                *mode,
            ],
            check=True,
            cwd=ROOT.parents[1],
        )


if __name__ == "__main__":
    main()
