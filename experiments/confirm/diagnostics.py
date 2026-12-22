"""Post hoc descriptions of the matched study from the public indicators only.

These checks neither choose nor change a test of the four frozen quantities.
"""

import argparse
from collections import Counter

import numpy as np

from experiments.delivery import assess
from experiments.delivery import design as old
from experiments.delivery.heldout import by_item
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, measure, release
from experiments.shift import design as original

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


def detail(data, vectors, scores):
    """Hold one instruction and its position fixed on all 96 problems."""
    flags = analysis.tensor(data)
    distances = np.stack([vectors[i, 128][3:] for i in range(96)]).reshape(96, 2, 2, 3)
    keys = ("D", "L", "P", "loss_earlier", "loss_selected", "loss_later", "strict_selected")
    contrasts = {}
    for s in range(2):
        for pos, side in enumerate(("before", "after")):
            rates = flags[:, :, s, pos].mean(axis=2) * 100
            values = analysis.paired_metrics(distances[:, s, pos], rates)
            for k in keys:
                contrasts[s + 1, side, k] = values[k]
        for k in keys:
            contrasts[s + 1, "after_minus_before", k] = (
                contrasts[s + 1, "after", k] - contrasts[s + 1, "before", k]
            )
    for k in keys:
        contrasts[0, "interaction", k] = (
            contrasts[1, "after_minus_before", k] - contrasts[2, "after_minus_before", k]
        )
        for a in ("before", "after"):
            for b in ("before", "after"):
                x = (contrasts[1, a, k] + contrasts[2, b, k]) / 2
                if not np.allclose(x, scores[f"{a}_{b}"][k], atol=1e-9, rtol=0):
                    raise ValueError("Placement cells do not recover paired means")
    weights = measure.weights(96)
    intervals = measure.bootstrap(np.column_stack(list(contrasts.values())), weights)
    return [[*key, *fmt(x)] for key, x in zip(contrasts, intervals, strict=True)]


def stops(data):
    """All assigned coding replies, cross-classified by termination and rule."""
    rows = []
    for v in d.VERSIONS:
        for stop in ("end_turn", "max_tokens", "refusal"):
            subset = [
                r
                for (model, _, task, _, _, flip), r in data.items()
                if model == v and task == 1 and flip == 0 and r["stop"] == stop
            ]
            rows.append(
                [
                    v,
                    stop,
                    len(subset),
                    *(
                        sum(r[name] for r in subset)
                        for name in ("function", "closed_function", "fence_only")
                    ),
                ]
            )
    return rows


def difference(first, second, draws=20_000, chunk=256):
    """Independent within-topic resampling of two different 96-problem panels."""
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape or a.ndim != 2 or len(a) != 96:
        raise ValueError("Two panels with matching columns required")
    samples = np.empty((draws, a.shape[1]))
    left, right = (np.random.default_rng(s) for s in (22122026, 22122029))

    def resample(x, rng, n):
        j = rng.integers(24, size=(n, 4, 24)) + 24 * np.arange(4)[None, :, None]
        return x[j].mean((1, 2))

    for start in range(0, draws, chunk):
        n = min(draws - start, chunk)
        samples[start : start + n] = resample(b, right, n) - resample(a, left, n)
    x, y = a.mean(axis=0), b.mean(axis=0)
    return np.column_stack((x, y, y - x, *np.quantile(samples, [0.025, 0.975], axis=0)))


def panels(new):
    """Keep the frozen coding statistics for each panel and contrast the two means."""
    old_data = assess.load(assess.A, old.OUT)
    items = release.load_items(original.OUT / release.NAMES[1])[release.MAIN]
    edges = ("47_48", "48_5", "5_55")
    first = {}
    for step, edge in zip(("earlier", "selected", "later"), edges, strict=True):
        a, b = edge.split("_")
        for metric, source in (("J", "j"), ("distance", "mmd_code")):
            first[metric + "_" + step] = np.array([r[source + "_" + edge] for r in items])
        for metric, source in (("loss", "function"), ("strict", "closed_function")):
            first[metric + "_" + step] = 100 * by_item(old_data, source, a, b)
    first["D"] = first["distance_earlier"] - first["distance_selected"]
    first["L"] = first["loss_selected"] - first["loss_earlier"]
    first["P"] = first["strict_selected"] - first["loss_selected"]
    first["E"] = first["J_selected"] - (first["J_earlier"] + first["J_later"]) / 2
    result = difference(
        np.column_stack(list(first.values())), np.column_stack([new[k] for k in first])
    )
    return [[name, *fmt(z)] for name, z in zip(first, result, strict=True)]


def check(out=d.OUT, write=False):
    data, vectors, _ = observations.read(out)
    scores = analysis.assemble(data, vectors)[0]
    stats = scores["assigned"]
    calibrate.save_csv(
        out / "panels.csv",
        ("measure", "first", "matched", "mean", "low", "high"),
        panels(stats),
        write,
    )
    calibrate.save_csv(
        out / "wording.csv",
        ("instruction", "position", "measure", "mean", "low", "high"),
        detail(data, vectors, scores),
        write,
    )
    calibrate.save_csv(
        out / "stops.csv",
        ("model", "stop", "n", "function", "strict", "fence_only"),
        stops(data),
        write,
    )
    calibrate.save_csv(
        out / "slices.csv", ("sample", "n", *analysis.PRIMARY), slices(data, stats), write
    )
    calibrate.save_csv(out / "signs.csv", ("sign_D", "sign_L", "n"), distribution(stats), write)
    calibrate.save_csv(
        out / "additional.csv", ("measure", "mean", "low", "high"), comparisons(data, stats), write
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild six public tables offline")
    check(write=parser.parse_args().write)
    print("Verified post hoc checks.")
