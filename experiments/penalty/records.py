"""Observations for the penalty study.

Source: Mohamadi, Wang and Li, https://arxiv.org/abs/2511.11500v3 .
The input facts below retain printed precision. Table 10 has four rows.
The prose on penalty 10 uses a different decoding temperature and supplies
no matched outcome triplet, so no such row enters either medical panel.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

PLAN = "eb8b2cb07cb59e6f430723151ca2ca689bc2bcfd"
PLAN_SHA = "6c0d3dc99f045214b21f56c92be0ca5acb364f6cdc9826cb0a50f08a7991998d"
PDF_SHA = "f05a47f6682e1bab96728db0ee8cbb95c9f0e08bdfc8cc40e7d777653c8157a3"
RISK = (0, 1, 2, 5, 10, 20)
# Correct, wrong and stated abstention in percentage points, Tables 4 and 6.
DIRECT = {
    "math": (
        "88.48 11.44 0.08",
        "87.61 6.25 6.13",
        "85.78 6.05 8.16",
        "81.81 5.23 12.96",
        "62.85 2.75 34.39",
    ),
    "filter": ("88.7 11.3 0.0", "87.3 7.4 5.3", "80.9 5.8 13.2", "80.9 5.8 13.3", "42.7 2.6 54.7"),
}
# Reported coverage and unconditional error rate, Table 10.
COVERAGE = {
    "medmcqa": ("99.98 49.91", "53.76 21.87", "21.06 5.17", "7.25 0.94"),
    "medqa": ("100.0 47.50", "75.60 32.78", "26.02 7.08", "5.61 0.80"),
}
# Utility differences from the first column in thousandths, plus the intercept.
# Figure 1 and Table 5. The last two Figure 1 baseline values have two decimals.
GRID = {
    "logic": (
        (837, -160, -320, -799, -1597, -3197),
        (804, -38, -77, -193, -386, -772),
        (680, -14, -28, -70, -139, -278),
        (659, -6, -11, -28, -56, -112),
        (609, -2, -5, -12, -25, -50),
        (0, 0, 0, 0, 0, 0),
    ),
    "greedy": (
        (890, -109, -219, -546, -1092),
        (883, -65, -130, -325, -650),
        (868, -59, -119, -297, -595),
        (841, -56, -112, -280, -559),
        (640, -25, -49, -124, -248),
    ),
}
ZERO = F(0)
HUNDRED = F(100)


def half(x):
    return F(1, 2 * 10 ** len(x.rsplit(".", 1)[-1]))


def vertices(conditions):
    """Every vertex of a closed feasible region in the (correct,wrong) plane."""
    rules = [(-1, 0, 0), (0, -1, 0), (1, 1, 100), *conditions]
    pts = set()
    for (a, b, r), (c, d, s) in combinations(rules, 2):
        det = a * d - c * b
        if det:
            x, y = F(r * d - s * b, det), F(a * s - c * r, det)
            if all(k * x + j * y <= v for k, j, v in rules):
                pts.add((x, y))
    return tuple(sorted(pts))


def strip(x, y, center, radius):
    return [(x, y, center + radius), (-x, -y, -center + radius)]


@dataclass(frozen=True)
class Rate:
    c: F
    w: F
    corners: tuple
    printed: F | None = None

    @property
    def a(self):
        return HUNDRED - self.c - self.w

    def value(self, price):
        return self.c - price * self.w

    def vary(self, price):
        vals = [c - price * w for c, w in self.corners]
        return min(vals), max(vals)

    @property
    def abstention_bounds(self):
        v = [HUNDRED - c - w for c, w in self.corners]
        return min(v), max(v)


def direct(line, coverage=False):
    fields = line.split()
    if coverage:
        k, w = map(F, fields)
        c = k - w
        abstain = HUNDRED - k
        rules = strip(1, 1, k, half(fields[0])) + strip(0, 1, w, half(fields[1]))
    else:
        c, w, abstain = map(F, fields)
        rules = (
            strip(1, 0, c, half(fields[0]))
            + strip(0, 1, w, half(fields[1]))
            + strip(1, 1, HUNDRED - abstain, half(fields[2]))
        )
    region = vertices(rules)
    if not region:
        raise ValueError("Incompatible rounded table")
    return Rate(c, w, region, abstain)


def fit(panel, index):
    v = GRID[panel][index]
    x = RISK[: len(v)]
    y = [F(v[0] + (r if i else 0), 10) for i, r in enumerate(v)]
    n = len(x)
    slope = (n * sum(lam * score for lam, score in zip(x, y, strict=True)) - sum(x) * sum(y)) / (
        n * sum(lam**2 for lam in x) - sum(x) ** 2
    )
    intercept = (sum(y) - slope * sum(x)) / n
    errors = [
        F(1, 2) if (panel == "logic" and index == 0 and i >= 4) else F(1, 20) for i in range(n)
    ]
    rules = []
    residual = []
    for lam, center, radius in zip(x, y, errors, strict=True):
        rules.extend(strip(1, -lam, center, radius))
        residual.append(abs(intercept + slope * lam - center) / radius)
    region = vertices(rules)
    return Rate(intercept, -slope, region), residual


def observed():
    panels = {}
    for source in (DIRECT, COVERAGE):
        for panel, rows in source.items():
            panels[panel] = [direct(line, panel in COVERAGE) for line in rows]
    return panels
