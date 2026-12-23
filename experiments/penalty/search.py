"""Optional construction. Solve a small integer feasibility system per panel.

Use highspy 1.12.0 with NumPy. Verifying an existing certificate needs neither.
Several solutions can exist. The default command never imports this module.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

from . import filters, overlap, records


def find(panel):
    import highspy

    h = highspy.Highs()
    h.setOptionValue("threads", 1)
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", 20)
    h.setOptionValue("random_seed", 0)
    groups = overlap.strata(panel)
    m = len(groups)
    cells = {}
    for j, n in enumerate(groups, 1):
        for t, y in product(range(m + 1), range(2)):
            if t or not y:
                cells[j, t, y] = h.addVariable(lb=0, ub=16 * n, type=highspy.HighsVarType.kInteger)
        row = [(t, v) for (s, t, _), v in cells.items() if s == j]
        h.addConstr(sum(v for _, v in row) == n * 16)
        h.addConstr(sum(v for t, v in row if t < j) <= 7 * n)
        if j < m:
            h.addConstr(sum(v for t, v in row if t > j) <= 8 * n)
    for i, data in enumerate(records.observed()[panel]):
        grid = filters.feasible(panel, i, data)
        scale = 16 * filters.SIZE[panel] / records.HUNDRED
        opts = [(int(c * scale), int(w * scale), h.addBinary()) for c, w in grid]
        h.addConstr(sum(r[2] for r in opts) == 1)
        for col in range(2):
            expr = sum(v for (_, t, y), v in cells.items() if t > i and y == 1 - col)
            h.addConstr(expr == sum(r[col] * r[2] for r in opts))
        if i:
            count, cc, ww = overlap.TARGETS[panel][i - 1]
            for grade, score in ((1, cc), (0, ww)):
                lo, hi = overlap.limits(16 * count, score)
                total = sum(v for (s, t, y), v in cells.items() if s <= i and t > 0 and y == grade)
                h.addConstr(total >= lo)
                h.addConstr(total <= hi)
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"Could not construct a population for {panel}: {h.getModelStatus()}")
    examples = [
        dict(panel=panel, cohort=s, kept_for=t, correct=y, slots=round(h.val(v)))
        for (s, t, y), v in cells.items()
        if h.val(v) > 0.5
    ]
    overlap.verify(panel, examples)
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="New .csv file for a synthetic certificate")
    args = parser.parse_args()
    rows = []
    for panel in overlap.TARGETS:
        rows.extend(find(panel))
        print("Verified constructed example for", panel)
    with args.path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
