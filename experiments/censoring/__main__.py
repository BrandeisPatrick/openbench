"""Reconstruct censoring bounds for existing numerical Opus indicators offline."""

import argparse
from pathlib import Path

import numpy as np

from experiments.penalty.__main__ import encode

from . import bounds, conditioning, panels


def profile(codes, fence):
    bucket = codes if fence else codes // 2
    n_bins = 8 if fence else 4
    return (bucket[:, :, None] == np.arange(n_bins)).sum(axis=1)


def display(counts):
    return " ".join(str(int(t)) for t in counts)


def analyze(meta, left, right, count, fence):
    x, y = profile(left, fence), profile(right, fence)
    p, q = x.sum(axis=0), y.sum(axis=0)
    n = left.size
    low, high = bounds.extremes(p, q, n)
    (lp, lq), (hp, hq) = bounds.completions(p, q, n)
    a, b = p[: 1 + int(fence)].sum(), q[: 1 + int(fence)].sum()
    m, k = n - p.sum(), n - q.sum()
    d = 100 / n
    base = dict(**meta, questions=len(x), replies=n)
    result = dict(
        **base,
        visible_a=display(p),
        visible_b=display(q),
        unknown_a=m,
        unknown_b=k,
        min_different=low,
        max_different=high,
        minimum=d * low,
        maximum=d * high,
        early_low=d * (a - b - k),
        early_high=d * (a - b + m),
        lower_a=display(lp),
        lower_b=display(lq),
        upper_a=display(hp),
        upper_b=display(hq),
    )
    events = []
    if not fence:
        values = bounds.witnesses(x / left.shape[1], y / right.shape[1])
        maxima = np.rint(values.mean(axis=1) * n).astype(int)
        if max(0, max(maxima)) != low:
            raise ValueError("Event check disagrees with sharp bound")
        primary = meta["contrast"] == "release" and meta["panel"] == "matched"
        levels, null = bounds.limits(values, [count, *([3] if primary else [])])
        result.update(
            sensitivity_primary=100 * levels[-1] if primary else "",
            sensitivity_all=100 * levels[0],
            event_score=float(null.max()),
        )
        for j, (v, w) in enumerate(zip(maxima, null, strict=True), 1):
            events.append(
                dict(
                    **base,
                    mask=j,
                    event=" ".join(str(i + 1) for i in range(4) if j >> i & 1),
                    signed_count=v,
                    margin=d * v,
                    score=float(w),
                )
            )
    return result, events


def run():
    arms = panels.read()
    comparisons = list(panels.comparisons(arms))
    results = {"positions": [], "fence": [], "events": []}
    for meta, x, y in comparisons:
        for key in ("positions", "fence"):
            row, events = analyze(meta, x, y, len(comparisons), key == "fence")
            results[key].append(row)
            results["events"].extend(events)
        if results["positions"][-1]["min_different"] > results["fence"][-1]["min_different"]:
            raise ValueError("More information gave weaker bounds")
    results["within"], results["agreement"] = conditioning.conditional(comparisons)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path, help="Write a fresh set of numerical tables")
    args = p.parse_args()
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
        if any(args.export.iterdir()):
            raise ValueError("Use an empty directory")
    tables = run()
    for key, rows in tables.items():
        file = key + ".csv"
        if args.export:
            (args.export / file).write_text(encode(rows))
        elif encode(rows) != (panels.OUT / file).read_text():
            raise ValueError("Different " + file)
    print(
        "Exported" if args.export else "Verified",
        len(tables["positions"]),
        "comparisons of visible code markers",
    )


if __name__ == "__main__":
    main()
