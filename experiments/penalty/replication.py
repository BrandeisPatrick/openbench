"""Published abstention sweeps of Jha et al., arXiv:2601.20126v1, Tables 3-6.

Store reward in hundredths and each printed outcome in tenths of a point.
The sum is audited separately. No individual answers are inferred.
"""

from fractions import Fraction as F
from itertools import combinations, product
from typing import NamedTuple

from . import mass, records

PLAN = "0a94084129b382f4394dd5b33af7cb99857701ab"
PLAN_SHA = "d6db29024ff04d16ff61ee729e3566fad6608502787664b389e1308f671b728f"
PDF_SHA = "b6033cfa29e7ae738d11b8d42d341278f54ecc9c09b33a0d214a846851b9fd71"
# Read all three printed outcome rates explicitly, even if the sum is not 100.
ROWS = {
    "granite_rl": (
        (-50, 491, 508, 0),
        (-25, 464, 464, 70),
        (0, 150, 60, 780),
        (30, 0, 0, 1000),
    ),
    "qwen_rl": (
        (-50, 606, 393, 0),
        (-25, 600, 333, 65),
        (0, 557, 270, 160),
        (30, 480, 103, 410),
    ),
    "granite_random": (
        (-50, 390, 580, 30),
        (-40, 310, 560, 130),
        (-25, 390, 400, 210),
        (-20, 280, 340, 380),
        (-10, 200, 380, 420),
        (0, 130, 140, 730),
    ),
    "granite_targeted": (
        (-50, 480, 460, 40),
        (-25, 470, 450, 80),
        (0, 470, 460, 70),
        (10, 460, 490, 50),
    ),
    "math_targeted": (
        (-95, 252, 694, 54),
        (-90, 246, 688, 66),
        (-80, 324, 600, 76),
        (-75, 290, 586, 124),
        (-70, 280, 580, 180),
        (-60, 252, 488, 260),
        (-50, 213, 337, 444),
        (-25, 86, 101, 812),
        (-10, 34, 43, 923),
        (0, 19, 20, 961),
        (10, 6, 14, 980),
        (25, 7, 11, 982),
    ),
}
# Duplicate rows in Tables 1-2, tenths of stated abstention.
DUPLICATES = {
    ("granite_rl", -25): 70,
    ("granite_random", -25): 210,
    ("granite_targeted", -25): 80,
    ("qwen_rl", 30): 410,
    ("math_targeted", -50): 444,
}


class Outcome(NamedTuple):
    r: F
    c: F
    w: F
    a: F

    @property
    def missing(self):
        """Signed discrepancy. A negative number indicates excess printed mass."""
        return 100 - self.c - self.w - self.a

    @property
    def price(self):
        return (1 + self.r) / (1 - self.r)

    def score(self, reward, mode):
        # Assign a shortfall to a single category or remove the excess from
        # that category. Alternatively renormalize all three printed cells.
        value = self.c - self.w + reward * self.a
        if mode == "scaled":
            return value * 100 / (100 - self.missing)
        return value + {"abstain": reward, "correct": 1, "wrong": -1}[mode] * self.missing

    def bands(self):
        # Conservative display sensitivity. Add an unreported shortfall in
        # any proportions. For an excess, allow any cell to be reduced.
        row = (self.c, self.w, self.a)
        if self.missing < 0:
            high = tuple(min(100, z + F(1, 20)) for z in row)
            excess = sum(high) - 100
            return tuple(max(0, z - excess) for z in high), high
        low = tuple(max(0, z - F(1, 20)) for z in row)
        spare = 100 - sum(low)
        return low, tuple(k + spare for k in low)


def read(name):
    result = []
    for r, c, w, a in ROWS[name]:
        if (
            a != DUPLICATES.get((name, r), a)
            or min(a, c, w) < 0
            or c + w > 1000
            or min(a, c, w) + min(0, 1000 - c - w - a) < 0
            or not -100 < r < 100
        ):
            raise ValueError("Inconsistent row")
        result.append(Outcome(F(r, 100), F(c, 10), F(w, 10), F(a, 10)))
    if len({x.r for x in result}) != len(result) or result != sorted(result):
        raise ValueError("Invalid reward schedule")
    return result


def comparisons(items):
    good = bad = tied = robust_good = robust_bad = 0
    for x, y in items:
        if x.r == y.r:
            continue
        x, y = sorted((x, y))
        good += x.a < y.a
        bad += x.a > y.a
        tied += x.a == y.a
        robust_good += x.bands()[1][-1] < y.bands()[0][-1]
        robust_bad += x.bands()[0][-1] > y.bands()[1][-1]
    return dict(
        pairs=good + bad + tied,
        correct=good,
        reversed=bad,
        ties=tied,
        robust_correct=robust_good,
        robust_reversed=robust_bad,
    )


def outcomes(panel, rows):
    for x in rows:

        def gap(mode, x=x):
            return max([100 * x.r, *[y.score(x.r, mode) for y in rows]]) - x.score(x.r, mode)

        own = {mode: float(gap(mode)) for mode in ("abstain", "correct", "wrong", "scaled")}
        yield dict(
            panel=panel,
            reward=float(x.r),
            equivalent_price=str(x.price),
            correct=float(x.c),
            wrong=float(x.w),
            stated_abstention=float(x.a),
            signed_shortfall=float(x.missing),
            residual_abstention=float(100 - x.c - x.w),
            rounding_possible=int(abs(x.missing) <= F(3, 20)),
            **{k + "_regret": v for k, v in own.items()},
        )


def evaluate(first):
    groups = {name: read(name) for name in ROWS}
    by_panel, details, matches = [], [], []
    for name, items in groups.items():
        lines = list(outcomes(name, items))
        details.extend(lines)
        rows = [(s.c, s.w) for s in items]
        lo, hi = zip(*(s.bands() for s in items), strict=True)
        lower, upper = mass.bounds([x[:2] for x in lo], [x[:2] for x in hi])
        loss, _, _ = mass.decompose(rows)
        scaled = [(s.c * 100 / (100 - s.missing), s.w * 100 / (100 - s.missing)) for s in items]
        if not lower <= loss <= upper:
            raise ValueError("Invalid envelope")
        by_panel.append(
            dict(
                panel=name,
                n=len(items),
                **comparisons(combinations(items, 2)),
                nested=int(loss == 0),
                incompatible=float(loss),
                lower=float(lower),
                upper=float(upper),
                rescaled=float(mass.decompose(scaled)[0]),
                best_own=sum(x["abstain_regret"] == 0 for x in lines),
                beyond_rounding=sum(1 - x["rounding_possible"] for x in lines),
            )
        )
        for key in ("math", "medmcqa", "medqa"):
            labels = records.RISK[: len(first[key])]
            shared = sorted(set(labels) & {s.price for s in items})
            matches.append(
                dict(panel=name, source=key, shared=" ".join(map(str, shared)), n=len(shared))
            )
            if len(shared) >= 2:
                raise ValueError("Two or more shared penalties require a transfer test")
    granite = {k: v for k, v in groups.items() if k.startswith("granite")}
    controls = []
    for a, b in combinations(granite, 2):
        controls.append(dict(first=a, second=b, **comparisons(product(granite[a], granite[b]))))
    for how in ["within", "between", "combined"]:
        items = [
            (x, y)
            for (a, x), (b, y) in combinations([(k, x) for k, v in granite.items() for x in v], 2)
            if how == "combined" or (a == b) == (how == "within")
        ]
        controls.append(dict(first=how, second="all", **comparisons(items)))
    shared = []
    for reward in sorted({x.r for g in granite.values() for x in g}):
        z = {k: s.a for k, v in granite.items() for s in v if s.r == reward}
        if len(z) >= 2:
            shared.append(
                dict(
                    reward=float(reward),
                    **{k: float(z[k]) if k in z else "" for k in granite},
                    spread=float(max(z.values()) - min(z.values())),
                )
            )
    return dict(
        replication=by_panel,
        replication_rows=details,
        between=controls,
        matched=shared,
        shared=matches,
    )
