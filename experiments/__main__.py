"""Preview or run all six calibration panels, or verify all public numerical analyses offline."""

import argparse
import subprocess
import sys
from pathlib import Path

CALIBRATION = ("evidence", "replication")
CHECKS = (
    ("fusion.profiles", "--check"),
    ("fusion.reproduce",),
    ("transfer.analyze",),
    ("transfer.placement",),
    ("evidence", "--check"),
    ("replication", "--check"),
    ("replication.transfer_correction",),
    ("replication.rerun",),
    ("weighting",),
    ("weighting.sensitivity",),
    ("weighting.positions",),
    ("weighting.subsamples",),
    ("shift.calibrate",),
    ("shift.release",),
    ("shift.reference",),
    ("delivery.assess",),
    ("delivery.timing",),
    ("delivery.inspection",),
    ("delivery.heldout",),
    ("delivery.readers",),
    ("shift.windows",),
    ("shift.placement",),
    ("delivery.steps",),
    ("confirm.analysis",),
    ("confirm.boundary",),
    ("confirm.diagnostics",),
    ("confirm.components",),
    ("confirm.readers",),
    ("confirm.selection",),
    ("confirm.stress",),
    ("confirm.scope",),
    ("confirm.fallback",),
    ("identify",),
    ("objectives",),
    ("penalty",),
    ("censoring",),
    ("alignment",),
    ("paths",),
    ("graders",),
    ("cutoffs",),
    ("probe",),
    ("grading_results",),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Recompute all public analyses offline")
    mode.add_argument(
        "--run", action="store_true", help="Start or resume inference on a prepared GPU"
    )
    mode.add_argument("--verify", action="store_true", help="Validate the six local run folders")
    parser.add_argument("--out", type=Path, help="Parent directory of the six private run folders")
    args = parser.parse_args(argv)
    if args.check and args.out is not None:
        parser.error("--check only reads the public files in this checkout")
    if args.check:
        steps = CHECKS
    else:
        flags = ["--run"] if args.run else ["--verify"] if args.verify else []
        if args.out is not None:
            flags.extend(["--out", str(args.out.resolve())])
        steps = tuple((name, *flags) for name in CALIBRATION)
    for module, *options in steps:
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments." + module, *options],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )


if __name__ == "__main__":
    main()
