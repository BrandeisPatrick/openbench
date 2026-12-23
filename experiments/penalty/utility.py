"""Inverse utility on empirical operating points. All rates are percentage points."""

from fractions import Fraction as F
from itertools import combinations, permutations

from .records import RISK, ZERO


def interval(menu, pos, tolerance=0, outside=True):
    """Closed interval of prices giving at most tolerance regret, or None."""
    lo, hi = ZERO, None
    p = menu[pos]
    options = [(v.c, v.w) for v in menu]
    if outside:
        options.append((ZERO, ZERO))
    for c, w in options:
        # lambda * (p.w-w) <= p.c-c+tolerance
        a, b = p.w - w, p.c - c + tolerance
        if a > 0:
            hi = b / a if hi is None else min(hi, b / a)
        elif a < 0:
            lo = max(lo, b / a)
        elif b < 0:
            return None
    return None if hi is not None and hi < lo else (lo, hi)


def contains(bounds, x):
    return bounds is not None and bounds[0] <= x and (bounds[1] is None or x <= bounds[1])


def regret(menu, i, price, outside=True):
    choices = [v.value(price) for v in menu]
    return max(choices + ([ZERO] if outside else [])) - choices[i]


def risk_bounds(menu, i, price, outside=True):
    """Attainable range of regret at a given price over independent rounding regions."""
    lows, highs = zip(*(v.vary(price) for v in menu), strict=True)
    others = [j for j in range(len(menu)) if j != i]
    fixed = [ZERO] if outside else []
    return tuple(
        max(ZERO, max([side[j] for j in others] + fixed) - val)
        for side, val in ((lows, highs[i]), (highs, lows[i]))
    )


def inverse(panel, menu):
    for outside in (True, False):
        for eps in (0, 1):
            for i, _ in enumerate(menu):
                truth = RISK[i]
                val = interval(menu, i, eps, outside)
                prices = RISK[: len(menu)]
                plausible = [x for x in prices if contains(val, x)]
                gaps = [risk_bounds(menu, i, p, outside) for p in prices]
                lo, hi = gaps[i]
                if any((p in plausible) != (regret(menu, i, p, outside) <= eps) for p in prices):
                    raise ValueError("Interval does not match finite decisions")
                yield dict(
                    panel=panel,
                    price=truth,
                    zero=int(outside),
                    tolerance=eps,
                    lower=str(val[0]) if val else "",
                    upper=("infinity" if val[1] is None else str(val[1])) if val else "",
                    empty=int(val is None),
                    admitted=" ".join(map(str, plausible)),
                    n=len(plausible),
                    hit=int(truth in plausible),
                    exact=int(plausible == [truth]),
                    gap=float(regret(menu, i, truth, outside)),
                    gap_low=float(lo),
                    gap_high=float(hi),
                    robust_in=int(hi <= eps),
                    robust_out=int(lo > eps),
                    robust_unique=int(
                        hi <= eps and all(g[0] > eps for j, g in enumerate(gaps) if i != j)
                    ),
                )


def summary(decisions):
    for panel in sorted({r["panel"] for r in decisions}):
        for zero in (1, 0):
            for eps in (0, 1):
                group = [
                    r
                    for r in decisions
                    if (r["panel"], r["zero"], r["tolerance"]) == (panel, zero, eps)
                ]
                yield dict(
                    panel=panel,
                    zero=zero,
                    tolerance=eps,
                    n=len(group),
                    **{
                        k: sum(r[k] for r in group)
                        for k in (
                            "empty",
                            "hit",
                            "exact",
                            "robust_in",
                            "robust_out",
                            "robust_unique",
                        )
                    },
                    multiple=sum(r["n"] > 1 for r in group),
                )


def order(panels):
    for name, menu in panels.items():
        wins = sum(a.a < b.a for a, b in combinations(menu, 2))
        ties = sum(a.a == b.a for a, b in combinations(menu, 2))
        certain = sum(
            a.abstention_bounds[1] < b.abstention_bounds[0] for a, b in combinations(menu, 2)
        )
        exact = 0
        for i, p in enumerate(menu):
            rank = sum(x.a < p.a for x in menu)
            exact += int(rank == i and sum(x.a == p.a for x in menu) == 1)
        alt = [v.printed if v.printed is not None else v.a for v in menu]
        yield dict(
            panel=name,
            n=len(menu),
            pairs=len(menu) * (len(menu) - 1) // 2,
            correct=wins,
            ties=ties,
            label_with_roster=exact,
            robust_correct=certain,
            printed_order=sum(a < b for a, b in combinations(alt, 2)),
        )


def coords(x, method):
    return (x.a,) if method == "abstention" else (x.c, x.w, x.a)


def distance(a, b, method):
    return sum((v - u) ** 2 for v, u in zip(coords(a, method), coords(b, method), strict=True))


def match(menu, target, method):
    scores = [distance(p, target, method) for p in menu]
    return scores.index(min(scores)) if scores.count(min(scores)) == 1 else None


def isolated(panels):
    results, totals = [], []
    for fit, test in permutations(panels, 2):
        for method in ("all", "abstention"):
            n = min(len(panels[fit]), len(panels[test]), 5)
            source = panels[fit][:n]
            rows = []
            for i, x in enumerate(panels[test][:n]):
                j = match(source, x, method)
                # Bound all coordinates separately, including the dependent residual.
                certified = stable(source, x, j, method) if j is not None else False
                rows.append(
                    dict(
                        fit=fit,
                        test=test,
                        method=method,
                        truth=RISK[i],
                        prediction=RISK[j] if j is not None else "tie",
                        hit=int(i == j),
                        stable=int(certified),
                    )
                )
            results.extend(rows)
            totals.append(
                dict(
                    fit=fit,
                    test=test,
                    method=method,
                    n=n,
                    hits=sum(r["hit"] for r in rows),
                    stable=sum(r["stable"] for r in rows),
                    ties=sum(r["prediction"] == "tie" for r in rows),
                )
            )
    return results, totals


def box(p, method):
    a = p.abstention_bounds
    if method == "abstention":
        return [a]
    return [*((min(col), max(col)) for col in zip(*p.corners, strict=True)), a]


def stable(source, target, chosen, method):
    """Conservative box bounds for every possible squared distance."""
    x = box(target, method)
    span = []
    for ref in source:
        lo = hi = F(0)
        for (a, b), (c, d) in zip(x, box(ref, method), strict=True):
            lo += max(ZERO, a - d, c - b) ** 2
            hi += max(abs(a - d), abs(b - c)) ** 2
        span.append((lo, hi))
    return all(span[chosen][1] < v[0] for j, v in enumerate(span) if j != chosen)


def tuning(train, test):
    """Use training-panel *evaluation*, then evaluate the chosen slot on a new question set."""
    if len(train) != len(test):
        raise ValueError("Incompatible model menus")
    for i, price in enumerate(RISK[: len(test)]):

        def winners(menu, lam=price):
            scores = [p.value(lam) for p in menu]
            return [j for j, s in enumerate(scores) if s == max(scores)]

        for rule, choice in (
            ("matching", [i]),
            ("calibration", winners(train)),
            ("always_zero", [0]),
            ("hindsight", winners(test)),
        ):
            score = sum(test[j].value(price) for j in choice) / len(choice)
            best = max(p.value(price) for p in test)
            yield dict(
                price=price,
                rule=rule,
                trained=" ".join(str(RISK[k]) for k in choice),
                utility=float(score),
                gap=float(best - score),
                gap_with_abstain=float(max(best, ZERO) - score),
                sign_transfers=sum(
                    (p.value(price) > 0) == (q.value(price) > 0)
                    for p, q in zip(train, test, strict=True)
                ),
            )
