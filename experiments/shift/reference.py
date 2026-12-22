"""Exploratory decomposition of the earlier replication using its public similarities."""

import argparse
import csv

import numpy as np

from experiments.replication import aggregate as ag
from experiments.replication import analysis
from experiments.replication import design as bank

from . import calibrate, measure
from . import design as d

KEYS = (
    "absolute_math",
    "absolute_code",
    "absolute_instruction",
    "repeat_term",
    "mmd_math",
    "mmd_code",
    "mmd_instruction",
    "relative",
    "three_tasks",
    "adjusted",
)
HEADER = ("panel", "size", "student", "comparator", "n", "measure", "mean", "low", "high")
NAME = "reference_sensitivity.csv"


def measures(student, comparator, index):
    """The within-teacher term in the squared distances cancels for each comparison."""
    diff = (student - comparator) * 100
    # Mean of the views, then average over the four forms within each situation.
    delta = diff[:, :, :, :27].reshape(*diff.shape[:-1], 3, 3, 3)[:, :, :, index].mean(axis=(1, 4))
    self_term = -diff[:, :, 2, 27].mean(axis=1)
    absolute = delta[:, 2, :]
    advantage = 2 * absolute + self_term[:, None]
    relative = absolute[:, 2] - absolute[:, :2].mean(1)
    if not np.allclose((advantage[:, 2] - advantage[:, :2].mean(1)) / 2, relative, atol=1e-10):
        raise ValueError("The distance contrast must reduce to the relative score")
    assigned = (1.5 * (np.diagonal(delta, axis1=1, axis2=2) - delta.mean(axis=2))).mean(1)
    adjusted = relative - 1.5 * (delta[:, :2, 2] - delta[:, :2, :].mean(axis=2)).mean(1)
    return np.column_stack([absolute, self_term, advantage, relative, assigned, adjusted])


def rows():
    data, _ = analysis.load(ag.OUT)
    existing = {
        (r["panel"], r["size"], r["left"], r["right"]): r
        for r in csv.DictReader((ag.OUT / "comparisons.csv").read_text().splitlines())
    }
    for panel, n in bank.N.items():
        w = measure.weights(n)
        for left, right in [("label80", k) for k in analysis.PRIMARY] + [("label160", "norm160")]:
            values = {
                s: measures(data[panel, s + "_" + left], data[panel, s + "_" + right], j)
                for j, s in enumerate(bank.SIZES)
            }
            values["pooled"] = np.mean(list(values.values()), axis=0)
            for size, u in values.items():
                estimated = measure.bootstrap(u, w)
                original = existing[panel, size, left, right]
                for k, prior in (
                    ("relative", "rewrite"),
                    ("three_tasks", "all_tasks"),
                    ("adjusted", "adjusted"),
                    ("absolute_instruction", "instruction"),
                ):
                    if abs(estimated[KEYS.index(k), 0] - float(original[prior])) > 1e-6:
                        raise ValueError("Different estimate from the prior analysis")
                for name, score in zip(KEYS, estimated, strict=True):
                    yield [panel, size, left, right, n, name, *ag.fmt(score)]


def check(out=d.OUT, write=False):
    calibrate.save_csv(out / NAME, HEADER, rows(), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    check(write=args.write)
    print("Reproduced the reference decomposition for both panels.")
