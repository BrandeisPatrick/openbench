"""Post hoc descriptions of the matched study from the public indicators only.

These checks neither choose nor change a test of the four frozen quantities.
"""

import argparse
from collections import Counter

import numpy as np

from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, measure

from . import analysis, observations
from . import design as d


def slices(data, stats):
    """Observed means by study design and response length, without reweighting."""
    keep = np.ones((96, 2), bool)
    for (_, i, t, _, _, flip), r in data.items():
        if flip == 0 and r["chars"] < 128:
            keep[i, 0] = False
            if t == 1:
                keep[i, 1] = False
    groups = {
        "assigned": np.arange(96),
        "full_all": np.flatnonzero(keep[:, 0]),
        "full_code": np.flatnonzero(keep[:, 1]),
    }
    for k in range(4):
        groups[f"batch_{k}"] = list(d.cases(k))
        groups[f"topic_{k}"] = np.arange(24 * k, 24 * k + 24)
    return [
        [name, len(ids), *fmt([stats[k][ids].mean() for k in analysis.PRIMARY])]
        for name, ids in groups.items()
        if len(ids)
    ]


def distribution(stats):
    """Signs of the two within-problem estimates, including ties."""
    counts = Counter(
        zip(np.sign(stats["D"]).astype(int), np.sign(stats["L"]).astype(int), strict=True)
    )
    return [[i, j, counts[i, j]] for i in (-1, 0, 1) for j in (-1, 0, 1)]


def comparisons(data, stats):
    """Compare adjacent losses and repeat the contrast using a common distance."""
    refund = np.zeros((4, 96))
    for (v, i, t, _, _, flip), r in data.items():
        if not flip and t == 1 and r["refused"]:
            refund[d.VERSIONS.index(v), i] += 25
    loose = stats["loss_selected"] - stats["loss_later"]
    strict = stats["strict_selected"] - stats["strict_later"]
    # Credit refusals as successes, holding the original four replies per problem.
    sensitivity = np.diff(refund, axis=0)
    changes = {
        "middle_minus_later_function": loose,
        "middle_minus_later_strict": strict,
        "middle_minus_later_parser_change": strict - loose,
        "L_credit_refusals": stats["L"] + sensitivity[0] - sensitivity[1],
        "loss_credit_refusals": stats["loss_selected"] - sensitivity[1],
    }
    for measure_name in ("def128", "function", "closed_function"):
        key = "binary_" + measure_name + "_"
        changes[key + "middle_minus_earlier"] = stats[key + "1"] - stats[key + "0"]
        changes[key + "middle_minus_later"] = stats[key + "1"] - stats[key + "2"]
    estimates = measure.bootstrap(np.column_stack(list(changes.values())), measure.weights(96))
    return [[name, *fmt(x)] for name, x in zip(changes, estimates, strict=True)]


def check(out=d.OUT, write=False):
    data, vectors, _ = observations.read(out)
    stats = analysis.assemble(data, vectors)[0]["assigned"]
    calibrate.save_csv(
        out / "slices.csv", ("sample", "n", *analysis.PRIMARY), slices(data, stats), write
    )
    calibrate.save_csv(out / "signs.csv", ("sign_D", "sign_L", "n"), distribution(stats), write)
    calibrate.save_csv(
        out / "additional.csv", ("measure", "mean", "low", "high"), comparisons(data, stats), write
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild three public tables offline")
    check(write=parser.parse_args().write)
    print("Verified post hoc checks.")
