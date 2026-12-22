"""Regenerate or verify the seed and weighting analysis from public data."""

import argparse
import csv
import io
import json
from pathlib import Path

from . import data, projection


def run(folder, write):
    rows, calls = projection.compute(data.load(folder))
    buf = io.StringIO()
    output = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
    expected = {
        "projections.csv": buf.getvalue(),
        "decision.json": json.dumps(calls, indent=2, sort_keys=True) + "\n",
    }
    for filename, content in expected.items():
        path = folder / filename
        if write:
            path.write_bytes(content.encode("utf-8"))
        elif path.read_bytes() != content.encode("utf-8"):
            raise ValueError("Mismatch in " + filename)
    print("Verified", len(rows), "results from Li et al. public scores.", json.dumps(calls))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=data.ROOT / "results")
    p.add_argument(
        "--source", type=Path, help="Validate pinned upstream checkout and derive counts"
    )
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.source:
        if not args.write:
            p.error("Rebuilding from the source data requires --write")
        data.export(args.source, args.root)
    run(args.root, args.write)


if __name__ == "__main__":
    main()
