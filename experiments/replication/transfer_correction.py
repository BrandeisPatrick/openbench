"""Audit the prespecified transfer intervals and correct the family size from six to nine."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import aggregate, analysis, design, transfer

OUTPUT = "transfer_correction.csv"


def ranks(n_draws, family):
    """One-based ranks, rounding the two tails outwards as in the protocol."""
    if n_draws <= 0 or family <= 0:
        raise ValueError("Positive resample and comparison counts required")
    tail = n_draws // (40 * family)  # 0.05 divided across two tails and all comparisons
    if tail == 0:
        raise ValueError("Insufficient resamples for this family")
    return tail, n_draws - tail


def compare(data):
    # Reproduce the published calculation, including all original sign checks.
    original = transfer.compute(data)
    if len(original) != 9 or len(transfer.COMPARISONS) != 9:
        raise ValueError("Expected nine transfer comparisons")
    weights = analysis.weights(48)
    prior = np.array(ranks(len(weights), 6)) - 1
    adjusted = np.array(ranks(len(weights), len(original))) - 1
    revised = []
    for row in original:
        a, b = row["left"], row["right"]
        delta = np.stack([data[f"{s}_{a}"] - data[f"{s}_{b}"] for s in design.SIZES])
        # The original source weights are 1/4, 1/4 and 1/2. Keep the original draw order.
        values = 100 * (delta[..., 0] + delta[..., 1] + 2 * delta[..., 2]) / 4
        draws = np.sort(weights @ values.mean((0, 2)))
        old_low, old_high = draws[prior]
        low, high = draws[adjusted]
        size_word = min(*values.mean((1, 2)), *values.mean((0, 1)))
        if (
            abs(row["adjusted_low"] - old_low) > 5.1e-9
            or abs(row["adjusted_high"] - old_high) > 5.1e-9
            or row["flag"] != (min(size_word, old_low) > analysis.EPS)
        ):
            raise ValueError("Prespecified calculation changed")
        revised.append(
            analysis.numeric(
                dict(
                    left=a,
                    right=b,
                    gap=row["gap"],
                    original_low=old_low,
                    original_high=old_high,
                    nine_low=low,
                    nine_high=high,
                    original_flag=row["flag"],
                    nine_flag=min(size_word, low) > analysis.EPS,
                )
            )
        )
    return revised


def verify(root, write=False):
    transfer.verify(root)
    rows = compare(transfer.load(root))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    contents = out.getvalue().encode()
    destination = root / OUTPUT
    if write:
        destination.write_bytes(contents)
    elif destination.read_bytes() != contents:
        raise ValueError("Corrected transfer table differs")
    changes = sum(r["original_flag"] != r["nine_flag"] for r in rows)
    print(f"Verified the nine-comparison correction. {changes} of 9 flags changed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=aggregate.OUT)
    p.add_argument("--write", action="store_true", help="Write the corrected comparison table")
    args = p.parse_args()
    verify(args.root, args.write)


if __name__ == "__main__":
    main()
