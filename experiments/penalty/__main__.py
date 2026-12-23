"""Verify the penalty audit, including the synthetic population, without a model."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

from . import calibration, examine, formatting, overlap, records, replication, utility

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SYNTHETIC = "6f34a0ea6c08dbe23b806ffe548f78e01ace5f1eadfaacbcd160b546bbab1ae5"


def example():
    for name, digest in (
        ("synthetic.csv", SYNTHETIC),
        ("protocol.md", records.PLAN_SHA),
        ("replication.md", replication.PLAN_SHA),
    ):
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed file " + name)
    with (ROOT / "synthetic.csv").open(newline="") as f:
        rows = [{k: v if k == "panel" else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if {r["panel"] for r in rows} != set(overlap.TARGETS):
        raise ValueError("Unknown or missing panel")
    return rows


def run():
    data, grid = examine.panels()
    inverse = [x for k, m in data.items() for x in utility.inverse(k, m)]
    if not all(q["in_cell"] for q in grid if q["panel"] == "logic"):
        raise ValueError("Logic reconstruction does not meet the transfer criterion")
    cross, totals = utility.isolated({k: m for k, m in data.items() if k != "greedy"})
    blocks, finite, filters_summary = examine.checks(data)
    table = example()
    replay = [r for name in overlap.TARGETS for r in overlap.verify(name, table)]
    for key in overlap.TARGETS:
        for i, r in enumerate(row for row in replay if row["panel"] == key):
            if not (0 <= r["correct"] <= r["slots"] and r["wrong"] >= 0):
                raise ValueError("Bad population")
            overlap.validate(key, i, r["correct"], r["wrong"])
    return dict(
        observations=list(examine.rates(data)),
        calibration=list(calibration.compute(data, replay)),
        affine=grid,
        ordering=list(utility.order(data)),
        intervals=inverse,
        inverse_summary=list(utility.summary(inverse)),
        transfer=cross,
        transfer_summary=totals,
        blocks=blocks,
        finite=finite,
        filters=filters_summary,
        synthetic_replay=replay,
        format_bounds=list(formatting.report()),
        format_replay=formatting.split(table),
        format_cost=list(formatting.charge(data["math"])),
        **replication.evaluate(data),
        tuning=list(utility.tuning(data["medmcqa"], data["medqa"])),
    )


def encode(rows):
    if not rows:
        raise ValueError("Empty results")
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in row.items()})
    return f.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write to a fresh, empty directory")
    p = parser.parse_args()
    if p.export:
        p.export.mkdir(exist_ok=True, parents=True)
        if any(p.export.iterdir()):
            raise ValueError("Destination not empty")
    results = run()
    for name, table in results.items():
        filename = name + ".csv"
        if p.export:
            (p.export / filename).write_text(encode(table))
        elif encode(table) != (OUT / filename).read_text():
            raise ValueError("Different " + filename)
    print("Exported" if p.export else "Verified", len(results), "tables on abstention penalties")


if __name__ == "__main__":
    main()
