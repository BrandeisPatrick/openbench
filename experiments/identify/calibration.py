"""Post hoc calibration checks. The acceptable offsets use the answers, for diagnosis only."""

import itertools

import numpy as np

from . import companions, predict
from . import design as d
from .specificity import ADAPT, UNIT, interval


def scores(delta, t):
    """The two normalized projected scores averaged over active channels."""
    return ((delta * t).sum(axis=-1) / np.square(t).sum(axis=-1)).mean(axis=-1)


def classify(z):
    return np.where(
        abs(abs(z) - 0.5) < predict.TOL, -2, np.where(abs(z) < 0.5, 0, np.sign(z))
    ).astype(int)


def valid_window(raw, expected):
    """All offsets yielding the correct sequence for known labels. Strict boundaries."""
    # An adaptive-to-unit switch needs raw - offset < -0.5. The reverse
    # needs raw - offset > +0.5. Unchanged pairs impose both inner bounds.
    lower = max(x - y - 0.5 for x, y in zip(raw, expected, strict=True) if y <= 0)
    upper = min(x - y + 0.5 for x, y in zip(raw, expected, strict=True) if y >= 0)
    return lower, upper


def inputs(names, grades, lengths, cap, domain, view):
    idx = slice(None) if domain == "all" else slice(0, 2)

    def get(size, role):
        j = names.index(d.model(size, role))
        v = grades[:, j, cap, 0, idx]
        y = np.log(lengths[:, j, cap, idx])
        channels = {
            "combined": [v, y],
            "accuracy": [v],
            "length": [y],
            "capped": [grades[:, j, cap, 1, idx]],
        }
        return np.stack(channels[view], axis=1)

    return get


def offsets(get, cap, left, right):
    """Apply one common offset, and separate paired-seed checks with other students."""
    (source,) = set(d.SIZES) - {left, right}
    t = np.mean([get(source, v) - get(source, u) for u, v in zip(UNIT, ADAPT, strict=True)], axis=0)

    def change(a, b):
        return scores(get(right, b) - get(left, a), t)

    pairs = list(itertools.product(range(2), range(2), range(3)))
    z = np.stack([change((UNIT, ADAPT)[u][s], (UNIT, ADAPT)[v][s]) for u, v, s in pairs])
    y = np.array([v - u for u, v, _ in pairs])
    seeds = np.array([s for _, _, s in pairs])
    lo, hi = valid_window(z[:, 0], y)
    initial = change("base", "base")
    early = change(companions.PRIMARY, companions.PRIMARY)
    balanced = z.mean(axis=0)
    window = dict(
        cap=d.CAPS[cap],
        first=left,
        second=right,
        lower=lo,
        upper=hi,
        initial=float(initial[0]),
        companion=float(early[0]),
        balanced=float(balanced[0]),
    )
    options = {
        "raw": np.zeros_like(balanced),
        "initial": initial,
        "companion": early,
        "panel": balanced,
        "other_seeds": np.stack([z[seeds != s].mean(axis=0) for s in seeds]),
    }
    for rotate in (1, -1):
        for a, b in itertools.product(range(2), repeat=2):
            options[f"seed{rotate:+d}_{a}{b}"] = np.stack(
                [
                    change((UNIT, ADAPT)[a][(s + rotate) % 3], (UNIT, ADAPT)[b][(s + rotate) % 3])
                    for s in seeds
                ]
            )
    hits = {k: classify(z - v) == y[:, None] for k, v in options.items()}
    return window, hits


def run(names, grades, lengths):
    bounds = []
    panel = []
    alternatives = []
    for c, cap in enumerate(d.CAPS):
        get = inputs(names, grades, lengths, c, "all", "combined")
        groups = {}
        for a, b in itertools.combinations(d.SIZES, 2):
            window, flags = offsets(get, c, a, b)
            bounds.append(window)
            for k, hits in flags.items():
                groups.setdefault(k, []).append(hits)
        for k, z in groups.items():
            all_hits = np.concatenate(z)
            unchanged = np.tile(np.repeat([True, False, False, True], 3), len(z))
            panel.append(
                dict(
                    cap=cap,
                    case=k,
                    n=len(all_hits),
                    no_alarm=int(all_hits[unchanged, 0].sum()),
                    direction=int(all_hits[~unchanged, 0].sum()),
                    **interval(all_hits.sum(axis=0)),
                )
            )
        for domain, view in itertools.product(
            ("all", "math"), ("combined", "accuracy", "length", "capped")
        ):
            f = inputs(names, grades, lengths, c, domain, view)
            methods = ("none", "base", companions.PRIMARY)
            result = {ref: [[], []] for ref in methods}
            for a, b in itertools.combinations(d.SIZES, 2):
                (source,) = set(d.SIZES) - {a, b}
                t = np.mean(
                    [f(source, v) - f(source, u) for u, v in zip(UNIT, ADAPT, strict=True)], axis=0
                )
                contrast = {ref: f(b, ref) - f(a, ref) if ref != "none" else 0.0 for ref in methods}
                for i, j, seed in itertools.product(range(2), range(2), range(3)):
                    z = f(b, (UNIT, ADAPT)[j][seed]) - f(a, (UNIT, ADAPT)[i][seed])
                    for ref in methods:
                        obs = z - contrast[ref]
                        verdict = classify(scores(obs, t))
                        result[ref][int(i != j)].append(verdict == j - i)
            for ref, (same, switch) in result.items():
                y = np.sum(same + switch, axis=0)
                alternatives.append(
                    dict(
                        cap=cap,
                        domain=domain,
                        view=view,
                        reference=ref,
                        no_alarm=int(np.sum(same, axis=0)[0]),
                        switch=int(np.sum(switch, axis=0)[0]),
                        n=36,
                        **interval(y),
                    )
                )
    return bounds, panel, alternatives
