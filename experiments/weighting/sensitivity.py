"""Post hoc paired differences for the two references and the fixed-weight controls."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import data
from . import projection as p


def differences(slopes):
    if slopes.shape[1] != len(p.CASES):
        raise ValueError("Missing target sizes")

    def mean(ref, key, subset):
        index = [p.CASES.index(p.Case(ref, key, g)) for g in subset]
        return slopes[:, index].mean(axis=1)

    def small(key):
        return mean("same", key, data.SIZES[:2])

    joint = small("fixed_label")
    math = small("math_only_label")
    inst = small("if_only_label")
    return {
        "same_minus_other": mean("same", "dn_label", data.SIZES)
        - mean("other", "dn_label", data.SIZES),
        "instructions_minus_math": inst - math,
        "joint_minus_instructions": joint - inst,
        "joint_minus_math": joint - math,
        "interaction": joint - inst - math,
        "dn_minus_instructions": small("dn_label") - inst,
    }


def compute(source):
    rows = []
    for cap in data.CAPS:
        x = p.slopes(source, cap)["all"]
        for name, values in differences(x).items():
            lo, hi, al, ah = np.sort(values[1:])[[499, 19499, 40, 19958]]
            rows.append(
                dict(
                    cap=cap,
                    comparison=name,
                    sizes=3 if name == "same_minus_other" else 2,
                    estimate=values[0],
                    low=lo,
                    high=hi,
                    adjusted_low=al,
                    adjusted_high=ah,
                )
            )
    return [
        {k: (round(float(v), 7) or 0.0) if isinstance(v, np.floating) else v for k, v in r.items()}
        for r in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data.ROOT / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = compute(data.load(args.root))
    target = args.root / "sensitivity.csv"
    tmp = io.StringIO()
    writer = csv.DictWriter(tmp, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = tmp.getvalue().encode()
    if args.write:
        target.write_bytes(output)
    elif target.read_bytes() != output:
        raise ValueError("Changed paired estimates")
    print("Verified twelve post hoc paired changes across references and weight settings.")


if __name__ == "__main__":
    main()
