"""Transfer to different students or expert runs. Dependence is explicit in panel IDs."""

from itertools import combinations, permutations, product

import numpy as np

from . import design as d
from .published import SCORES

ALL = (*d.DOMAINS, "science", "agent")
WU = ("wu4_full", "wu4_lora", "wu8_full", "wu8_lora")


def profiles(li):
    out = {name: np.array(z) / 1000 for name, z in SCORES.items()}
    out["wu_mean"] = np.mean([out[k] for k in WU], axis=0)
    out["li_experts"] = li[:, :4].mean(axis=0)
    for i, s in enumerate(d.SIZES):
        out["li_" + s] = li[i, [0, 4, 5, 6]]
    for key, q in out.items():
        if q.shape not in ((4, 3), (6, 5)) or not ((q >= 0) & (q <= 100)).all():
            raise ValueError(f"Invalid source {key}")
    return out


def tasks():
    for mixture in ("single", "multi"):
        yield "li_to_sun", "li_experts", "sun_" + mixture
    for s in d.SIZES:
        yield "sun_to_li", "sun_experts", "li_" + s
    for a, b in permutations(WU, 2):
        case = "method" if a[:3] == b[:3] else ("backbone" if a[4:] == b[4:] else "both")
        yield case, a, b
    yield "wu_to_wang", "wu_mean", "wang"
    for target in WU:
        yield "wang_to_wu", "wang", target


def error(key):
    # Each expert difference can move by twice its endpoint's half last digit.
    if key.startswith("li_"):
        return 0.0
    return 0.1 if key.startswith("wu") else 0.01


def interval_product(x, y, e, f):
    z = np.stack([(x + a * e) * (y + b * f) for a, b in product((-1, 1), repeat=2)])
    return float(z.min(axis=0).sum()), float(z.max(axis=0).sum())


def isolated(a, b):
    x = a[1:] - a[0]
    y = b[1:] - b[0]
    return dict(gains=d.nearest(y, x), endpoint=d.nearest(b[1:], a[1:]), largest=d.top(y)[0])


def run(li):
    source = profiles(li)
    calls, pairs, totals = [], [], []
    for case, left, right in tasks():
        a, b = source[left], source[right]
        if a.shape != b.shape:
            raise ValueError("Mismatched features")
        labels = ALL[: a.shape[1]]
        info = dict(case=case, fit=left, test=right)
        scores = isolated(a, b)
        summary = dict(**info, n=len(labels))
        for method, c in scores.items():
            summary[method] = int((c == np.arange(len(c))).sum())
        for j, label in enumerate(labels):
            calls.append(
                dict(**info, truth=label, **{k: d.label(p[j], labels) for k, p in scores.items()})
            )
        summary.update(pair_n=0, all_hits=0, outside=0, ambiguous=0, ties=0)
        for i, j in combinations(range(len(labels)), 2):
            x, y = a[i + 1] - a[j + 1], b[i + 1] - b[j + 1]
            mask = np.ones(len(labels), bool)
            mask[[i, j]] = False
            full = float(x @ y)
            off = float(x[mask] @ y[mask])
            lo, hi = interval_product(x[mask], y[mask], error(left), error(right))
            if not lo - d.EPS <= off <= hi + d.EPS:
                raise ValueError("Impossible interval")
            uncertain = int(lo <= d.EPS and hi >= -d.EPS)
            pairs.append(
                dict(
                    **info,
                    a=labels[i],
                    b=labels[j],
                    all_score=full,
                    outside_score=off,
                    low=lo,
                    high=hi,
                    ambiguous=uncertain,
                )
            )
            summary["pair_n"] += 1
            summary["all_hits"] += int(full > d.EPS)
            summary["outside"] += int(off > d.EPS)
            summary["ambiguous"] += uncertain
            summary["ties"] += int(abs(off) <= d.EPS)
        totals.append(summary)
    return calls, pairs, totals
