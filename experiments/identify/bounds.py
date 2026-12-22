"""Post hoc checks on the range of valid offsets for an observed contrast."""

from fractions import Fraction
from itertools import combinations, pairwise, product

import numpy as np

from . import design as d
from . import transfer
from .specificity import ADAPT, UNIT, interval

PLAN = "ea59e92a6ed02057bf018a3b88bf2a457ab0f1f1"
PLAN_HASH = "2286200ce924be24716293d3537942ae6f5fc4dd13240bebe008c5f1a84f1e03"

# Three-seed mean refusal decreases in percentage points, rounded as in Lu et al.
# https://arxiv.org/abs/2607.25063v1 (Tables 11 and 13). No individual outcomes.
BRANCHES = ("olmo_no_cpt", "olmo_web", "olmo_safety", "pythia_web", "pythia_safety")
EROSION = {
    "advbench": (21.6, 11.7, 8.4, 10.0, -0.3),
    "beavertails": (36.7, 33.0, 27.8, 32.7, 11.6),
    "xstest_unsafe": (55.0, 51.9, 35.7, 33.2, 20.2),
    "overall": (37.8, 32.2, 24.0, 25.3, 10.5),
}
LABELS = np.array([0, 1, -1, 0])


def best_offset(x, y, t):
    """Exact search. A decision can only change at a cut or between two cuts."""
    if t <= 0:
        raise ValueError("Orient measurements along a nonzero training contrast")
    x, y, t = (Fraction(str(v)) for v in (x, y, t))
    scores = (0, y, -x, y - x)
    cuts = sorted({q + sign * t / 2 for q in scores for sign in (-1, 1)})
    # Ties are never correct, so the optimum is attained in an open cell.
    points = [cuts[0] - t, cuts[-1] + t]
    points.extend((u + v) / 2 for u, v in pairwise(cuts))

    def count(offset):
        a, b, c, e = [v - offset for v in scores]
        return sum((abs(a) < t / 2, b > t / 2, c < -t / 2, abs(e) < t / 2))

    return max(map(count, points))


def diagnostics(x, y, t):
    """Any offset at a fixed scale, and any symmetric cutoff with rule 0 subtracted."""
    optimum = best_offset(x, y, t)
    a, b, c = (Fraction(str(v)) for v in (x, y, t))
    width = min(c - abs(a - b), a + b - c)
    gap = min(a, b) - abs(a - b)
    if (optimum == 4) != (width > 0):
        raise ValueError("The algebra and cut search disagree")
    return dict(x=x, y=y, t=t, width=float(width), oracle=optimum, anchored_gap=float(gap))


def pretraining():
    """The three other-branch calibrations per family use published, rounded means."""
    eps = 0.05
    for task, v in EROSION.items():
        for i, j in [*combinations(range(3), 2), (3, 4)]:
            for k in sorted(set(range(3)) - {i, j}):
                r = diagnostics(v[i], v[j], v[k])
                # Each criterion is a minimum of linear forms with coefficient
                # absolute values summing to three. Rounding can move it by <= .15.
                yield dict(
                    outcome=task,
                    first=BRANCHES[i],
                    second=BRANCHES[j],
                    source=BRANCHES[k],
                    **r,
                    width_sign_robust=int(abs(r["width"]) > 3 * eps + 1e-10),
                    gap_sign_robust=int(abs(r["anchored_gap"]) > 3 * eps + 1e-10),
                )


def math_contrasts(folder, names, grades):
    """AIME uses the average of the two suite scores, MATH-500 its own proportion."""
    idx = [names.index(m) for m in transfer.MATH_KEYS]
    raw = {
        "aime": np.take(grades[:, :, :, 0, :2], idx, axis=1).mean(axis=3),
        "math500": transfer.read(folder / transfer.MATH, len(grades) - 1),
    }
    roles = ("base", "s_singlemath", UNIT[0], ADAPT[0])
    if [d.model(s, r) for s in d.SIZES for r in roles] != transfer.MATH_KEYS:
        raise ValueError("Model order changed")

    def transform(v, scale):
        if scale == "points":
            return v
        a = v[:1]
        if np.any((a <= 0) | (a >= 100)):
            raise ValueError("Unbounded log odds")
        return np.log(a / (100 - a))

    cases, drops = [], []
    for c, cap in enumerate(d.CAPS):
        paired = {}
        for scale, train, test in product(("points", "logit"), raw, raw):
            a = transform(raw[train][:, :, c], scale).reshape(-1, 3, 4)
            b = transform(raw[test][:, :, c], scale).reshape(-1, 3, 4)
            scores = []
            for i, j in combinations(range(3), 2):
                (k,) = set(range(3)) - {i, j}
                t = a[:, k, 3] - a[:, k, 2]
                sign = float(np.sign(t[0]))
                x, y = (sign * float(b[0, u, 3] - b[0, u, 2]) for u in [i, j])
                row = dict(
                    cap=cap,
                    units=scale,
                    train=train,
                    test=test,
                    first=d.SIZES[i],
                    second=d.SIZES[j],
                    source=d.SIZES[k],
                    **diagnostics(x, y, abs(float(t[0]))),
                )
                for label, k0 in (("initial", 0), ("math", 1)):
                    adjust = b[:, j, k0] - b[:, i, k0]
                    correct = np.zeros(len(t), dtype=int)
                    for u, v in product(range(2), repeat=2):
                        delta = b[:, j, 2 + v] - b[:, i, 2 + u] - adjust
                        correct += transfer.ordered(delta, t) == v - u
                    if correct[0] > row["oracle"]:
                        raise ValueError("Predictions exceed bound")
                    row[label] = int(correct[0])
                    if label == "math":
                        scores.append(correct)
                cases.append(row)
            if scale == "points" and train == "aime":
                paired[test] = np.sum(scores, axis=0)
        drops.append(
            dict(
                cap=cap,
                contrast="aime_minus_math500",
                n=12,
                **interval(paired["aime"] - paired["math500"]),
            )
        )
    return cases, drops


def explain(x, y, t):
    """Use effects expressed in common units, all oriented along the training change."""
    a, b, c = (Fraction(str(v)) for v in (x, y, t))
    middle = (b - a) / 2
    width = min(c - abs(a - b), a + b - c)
    fit = (float(middle - width / 2), float(middle + width / 2)) if width > 0 else None
    lo, hi = abs(b - a), min(a, b)
    feasible = (float(lo), float(hi)) if lo < hi else None
    return {
        "observed_effects": [x, y],
        "calibration_effect": t,
        "best_correct_out_of_four": best_offset(a, b, c),
        "offset_interval_relative_to_first_rule": fit,
        "first_rule_cutoff_interval": feasible,
        "first_rule_works_at_half_calibration": lo < c / 2 < hi,
    }


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description=(
            "Check a signed score on two controlled updates and a third calibration update. "
            "Use the same units and orient effects so calibration is positive. "
            "Intervals are open. A null interval means no feasible choice."
        )
    )
    parser.add_argument("x", type=float, help="first measured effect")
    parser.add_argument("y", type=float, help="second measured effect")
    parser.add_argument("t", type=float, help="positive calibration effect")
    args = parser.parse_args()
    if not np.isfinite([args.x, args.y, args.t]).all() or args.t <= 0:
        parser.error("Supply finite effects and a positive scale")
    print(json.dumps(explain(args.x, args.y, args.t), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
