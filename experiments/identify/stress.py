"""Post hoc stress tests on individual benchmarks and common perturbations."""

from itertools import combinations, product
from math import sqrt

import numpy as np

from . import bounds, companions, rivals, sun, sun_controls
from . import design as d
from .specificity import ADAPT, FIXED, interval


def individual_suites(names, grades):
    """Use one accuracy at a time. Convert back to counts to preserve exact ties."""
    for c, cap in enumerate(d.CAPS):
        for j, (suite, (n, k)) in enumerate(d.SUITES.items()):
            total = n * k
            raw = grades[:, :, c, 0, j] * total / 100
            counts = np.rint(raw).astype(int)
            if np.max(abs(raw - counts)) > 1e-7:
                raise ValueError("Nonintegral recorded scores")
            for rival in FIXED:
                roles = (rival, ADAPT[0], companions.PRIMARY)
                x = {
                    (s, r): counts[:, names.index(d.model(s, r))]
                    for s, r in product(d.SIZES, roles)
                }
                result = dict(cap=cap, suite=suite, rival=rival, draws=total)
                for s in d.SIZES:
                    result[s + "_fixed"] = int(x[s, rival][0])
                    result[s + "_adaptive"] = int(x[s, ADAPT[0]][0])
                best = np.zeros(len(counts), dtype=int)
                matched = np.zeros(len(counts), dtype=int)
                empty = np.zeros(len(counts), dtype=int)
                for a, b in combinations(d.SIZES, 2):
                    (cal,) = set(d.SIZES) - {a, b}
                    t = x[cal, ADAPT[0]] - x[cal, rival]
                    u = x[a, ADAPT[0]] - x[a, rival]
                    v = x[b, ADAPT[0]] - x[b, rival]
                    good = t != 0
                    denom = np.where(good, t, 1)
                    empty += ~good
                    optimum = rivals.optimal(u / denom, v / denom) * good
                    best += optimum
                    ref = x[b, companions.PRIMARY] - x[a, companions.PRIMARY]
                    for i, m in product(range(2), repeat=2):
                        z = x[b, roles[m]] - x[a, roles[i]] - ref
                        # Integer distances to the three prototypes. Unresolved ties earn zero.
                        dist = np.stack([abs(z + t), abs(z), abs(z - t)], axis=1)
                        matched += (dist.argmin(axis=1) == m - i + 1) & (
                            (dist == dist.min(axis=1)[:, None]).sum(axis=1) == 1
                        )
                    if good[0]:
                        sign = int(np.sign(t[0]))
                        check = bounds.best_offset(
                            sign * int(u[0]), sign * int(v[0]), abs(int(t[0]))
                        )
                        if check != optimum[0]:
                            raise ValueError("Mismatch in scalar bound")
                if np.any(best < matched):
                    raise ValueError("Control exceeds the attainable count")
                result.update(empty=int(empty[0]), empty_samples=int((empty[1:] > 0).sum()))
                for col, val in (("companion", matched), ("best", best)):
                    q = interval(val)
                    result[col] = int(q["estimate"])
                    result[col + "_low"] = int(q["low"])
                    result[col + "_high"] = int(q["high"])
                    result[col + "_perfect"] = int((val[1:] == 12).sum())
                yield result


def shared_input(names, grades):
    """Move one reported mean by one standard error wherever the same value recurs."""
    t = sun.qwen(names, grades)
    norm = sun.dot(t, t)
    data = list(sun_controls.judgments())
    for model_key, dispersion in sun_controls.SD.items():
        for i, sign in product(range(3), (-1, 1)):
            step = sign * dispersion[i] / 100 / sqrt(5)
            right = {k: 0 for k in sun.PAIRS}
            count = changed = 0
            for meta, expr, v in data:
                weight = expr.get(model_key, 0)
                count += int(bool(weight))
                z = sun.dot(v, t) / norm
                new = float(z) + weight * step * float(t[i] / norm)
                decision = sun_controls.call(new, 0.5)
                changed += decision != sun_controls.call(z, 0.5)
                right[meta["change"]] += int(decision == meta["truth"])
            yield dict(
                profile=model_key,
                domain=sun_controls.DOMAINS[i],
                sign=sign,
                step=step,
                affected=count,
                changed=changed,
                **right,
                total=sum(right.values()),
            )
