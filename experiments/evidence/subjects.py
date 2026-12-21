"""Descriptive sensitivity of the original teacher test to subject-specific assignment."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import aggregate, analyze, models, public, rule
from .cases import DOMAINS

MAPPING = {"physics": "science", "math": "math", "program": "code"}


def subject_means(values):
    """18 test templates, six per subject. Preserve the original paired resamples."""
    if values.shape != (3, 6):
        raise ValueError("Expected three subjects and six templates in each")
    weights = rule.weights(24)[:, :18]
    if not np.allclose(weights.sum(axis=1), 0.75):
        raise ValueError("Unexpected domain weights")
    lo, _, hi = rule.interval((weights @ values.ravel()) / 0.75)
    return dict(mean=values.mean(), low=lo, high=hi)


def partition(advantage):
    """Input axes are subject teacher, question domain, template."""
    if advantage.shape != (3, 3, 6):
        raise ValueError("Expected three subject teachers")
    i = np.arange(3)
    correct = advantage[i, i, :]
    others = (advantage.sum(axis=0) - correct) / 2
    return {"assigned": correct, "other": others, "excess": correct - others}


def derive(matrix):
    expected = tuple(name for k in MAPPING for name in DOMAINS[k][3:])
    if expected != aggregate.FAMILIES["test"][:18]:
        raise ValueError("Unexpected subject order")
    rows = []
    for g in ("q4", "q8"):
        student, *alternatives = models.CANDIDATES[g]
        teachers = [g + "_" + subject for subject in MAPPING.values()]

        def distances(m, experts=teachers):
            values = []
            for t in experts:
                field = public.distance(m, [t], matrix, "field", "exact")
                trial = public.distance(m, [t], matrix, "trial", "exact")
                values.append(((field + trial) / 2)[:18].reshape(3, 6))
            return np.stack(values)

        ref = distances(student)
        for other in alternatives:
            contrast = partition(distances(other) - ref)
            result = {"left": student, "right": other}
            for key, v in contrast.items():
                for stat, value in subject_means(v).items():
                    result[key + "_" + stat] = value
            rows.append(analyze.report(result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=aggregate.DEST)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    public.validate_provenance(args.root)
    rows = derive(public.matches(args.root))
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    file = args.root / "subjects.csv"
    if args.write:
        file.write_bytes(buf.getvalue().encode())
    elif file.read_bytes() != buf.getvalue().encode():
        raise ValueError("Stale " + file.name)
    print("Verified", len(rows), "subject-specific teacher comparisons.")


if __name__ == "__main__":
    main()
