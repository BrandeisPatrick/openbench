"""Post hoc sensitivity of the writing and reading decomposition to forced choice."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .. import aggregate, rule
from ..analyze import report
from ..drafts import aggregate as drafts
from ..drafts import design
from . import analyze, statistics


def terms(pair, panels, mode):
    """The same four reader-writer cells under either request interface."""
    first, second = pair
    if pair not in statistics.PAIRS or mode not in statistics.ARMS:
        raise ValueError("Unknown comparison")

    def matched(reader, writer):
        col = design.conditions(reader[:2]).index((writer, 0))
        y = statistics.margins(panels[reader, "draft"][:, :, col], mode) @ statistics.SIGN
        return (y[:, 1] - y[:, 0]) / 2

    aa, ab = matched(first, first), matched(first, second)
    ba, bb = matched(second, first), matched(second, second)
    return dict(own=aa - bb, writing=(aa - ab + ba - bb) / 2, reading=(aa - ba + ab - bb) / 2)


def derive(panels):
    rows = []
    for pair in statistics.PAIRS:
        values = {m: terms(pair, panels, m) for m in statistics.ARMS}
        values["change"] = {k: values["restricted"][k] - v for k, v in values["original"].items()}
        for mode, data in values.items():
            if not np.allclose(data["own"], data["reading"] + data["writing"], atol=1e-12, rtol=0):
                raise ValueError("Decomposition failed")
            row = dict(left=pair[0], right=pair[1], interface=mode)
            for k, v in data.items():
                lo, _, hi = rule.paired(v)
                row[k] = v.mean()
                row[k + "_low"], row[k + "_high"] = lo, hi
            rows.append(report(row))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=analyze.DEST)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    analyze.validate(args.root, aggregate.DEST, drafts.DEST)
    data = analyze.read(args.root)
    analyze.check_readers(data, drafts.DEST)
    rows = derive(data)
    with (drafts.DEST / "roles.csv").open() as f:
        known = {(r["left"], r["right"]): r for r in csv.DictReader(f)}
    for row in rows:
        if row["interface"] == "original":
            existing = known[row["left"], row["right"]]
            if any(
                abs(v - float(existing[k])) > 1e-6 for k, v in row.items() if isinstance(v, float)
            ):
                raise ValueError("Original estimates do not match")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    file = args.root / "roles.csv"
    if args.write:
        file.write_bytes(buf.getvalue().encode())
    elif file.read_bytes() != buf.getvalue().encode():
        raise ValueError("Stale role decomposition")
    print("Verified", len(rows), "post hoc reader and writer comparisons.")


if __name__ == "__main__":
    main()
