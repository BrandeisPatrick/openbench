"""Check sampling budgets, choice and forecast uncertainty, and text order stability."""

import numpy as np

from . import design as d
from . import predict as p
from .specificity import interval


def sample(names, raw, trials=d.BOOT):
    """Sampling without replacement is conditional on the published counts."""
    rng = np.random.default_rng(d.SEED + 1)
    roles = sorted(
        {"base"} | {k for panel in d.PANEL.values() for opts in panel.values() for k in opts}
    )
    indexes = [names.index(d.model(s, t)) for s in d.SIZES for t in roles]
    panels = [(1, "1"), (2, "2"), (4, "4"), (6, "6"), (None, "all")]
    vals = np.empty((len(panels), trials, len(indexes), 6))
    size = 25
    questions = {s: np.empty((trials, size), dtype=np.int64) for s in d.SUITES}
    for j, (s, (n, draws)) in enumerate(d.SUITES.items()):
        count = raw[s][:, 0, 0][:, indexes].astype(int)
        for z in range(0, trials, 100):
            b = min(100, trials - z)
            keep = np.argpartition(rng.random((b, n)), size - 1, axis=1)[:, :size]
            questions[s][z : z + b] = keep
            observed = count[keep]
            for i, (k, _) in enumerate(panels):
                selected = (
                    observed if k is None else rng.hypergeometric(observed, draws - observed, k)
                )
                vals[i, z : z + b, :, j] = selected.mean(axis=1) * (100 / (k or draws))
    return roles, panels, vals, questions


def small_budget(names, raw, scores, trials=d.BOOT, sample_data=None):
    roles, panels, vals, _ = sample_data if sample_data is not None else sample(names, raw, trials)
    size = 25
    y = p.features(scores[:1], names, roles, "change", False)
    for i, (_, label) in enumerate(panels):
        simulated = vals[i].reshape(trials, 3, len(roles), 6)
        for task, classes in d.PANEL.items():
            hits = []
            for n, s in enumerate(d.SIZES):
                c = p.outside(y, s, classes)
                left = simulated[:, n, roles.index("base")]
                for j, targets in enumerate(classes.values()):
                    for role in targets:
                        right = simulated[:, n, roles.index(role)]
                        ix, _ = p.classify(right - left, c)
                        hits.append(ix == j)
            r = 100 * np.mean(hits, axis=0)
            low, h = np.quantile(r, [0.025, 0.975], method="inverted_cdf")
            yield dict(
                task=task,
                questions=size * len(d.SUITES),
                draws=label,
                n=len(hits),
                average=float(r.mean()),
                low=float(low),
                high=float(h),
                repetitions=trials,
            )


def best_value(selection, options):
    """Row-wise tie-averaged value of the source choice on the unseen outcomes."""
    mask = (selection.max(axis=1, keepdims=True) - selection) <= p.TOL
    return (options * mask).sum(axis=1) / mask.sum(axis=1)


def benchmark_resampling(data, names):
    by = p.features(data, names, d.MENU, "change", False)
    # batch, size, recipe, suite
    mat = np.stack([np.stack([by[s, t] for t in d.MENU], axis=1) for s in d.SIZES], axis=1)
    for way, idx in (("forward", 0), ("reverse", 1)):
        x = mat[:, :, :, idx::2]
        y = mat[:, :, :, 1 - idx :: 2]
        error = {k: [] for k in ("inferred", "known", "pooled", "carry", "unchanged")}
        for n in range(3):
            proto = np.delete(x, n, axis=1).mean(axis=1)
            outcome = np.delete(y, n, axis=1).mean(axis=1)
            rows = x[:, n]
            chosen, _ = p.classify(rows, proto[:, None])
            fit = outcome[np.arange(len(x))[:, None], chosen]
            prior = outcome.mean(axis=1, keepdims=True)
            fit = np.where((chosen < 0)[:, :, None], prior, fit)
            for method, forecast in zip(error, [fit, outcome, prior, rows, 0.0], strict=True):
                error[method].append(np.abs(forecast - y[:, n]).mean(axis=(1, 2)))
        errors = {k: np.mean(v, axis=0) for k, v in error.items()}
        for k, v in errors.items():
            yield dict(direction=way, measure="mae", policy=k, **interval(v))
            if k != "inferred":
                yield dict(
                    direction=way,
                    measure="mae_minus_inferred",
                    policy=k,
                    **interval(v - errors["inferred"]),
                )
        gains = {k: [] for k in ("small", "specialist", "general", "uniform", "hindsight")}
        for n in range(1, 3):
            for j in range(3):
                target = y[:, n, :, j]
                gains["small"].append(best_value(x[:, 0, :, j], target))
                gains["specialist"].append(target[:, j])
                gains["general"].append(best_value(x[:, 0].mean(axis=-1), target))
                gains["uniform"].append(target.mean(axis=1))
                gains["hindsight"].append(target.max(axis=1))
        values = {k: np.mean(v, axis=0) for k, v in gains.items()}
        for k, v in values.items():
            yield dict(direction=way, measure="gain", policy=k, **interval(v))
            if k != "hindsight":
                yield dict(
                    direction=way, measure="regret", policy=k, **interval(values["hindsight"] - v)
                )
            if k != "small":
                yield dict(
                    direction=way,
                    measure="gain_minus_small",
                    policy=k,
                    **interval(v - values["small"]),
                )


def opening_resampling(blocks):
    rng = np.random.default_rng(d.SEED + 2)
    h = np.column_stack([rng.multinomial(12, np.full(12, 1 / 12), d.BOOT) for _ in range(4)])
    weights = np.vstack([np.ones(48), h]) / 48
    # One feature vector per problem gives identical estimates to features of mean measurements.
    x = {
        key: weights @ np.stack([p.representation(u, True) for u in scores])
        for key, scores in blocks.items()
    }
    for problem, (labels, groups) in d.PAIRS.items():
        for change in ["original", "mean_test"] if problem == "merge" else ["original"]:
            wins = []
            single = []
            for g in groups:
                centers, _ = p.project_centers(x, groups, labels, g)
                a = x[g, labels[0]]
                b = x[g, "average" if change == "mean_test" and g.startswith("d") else labels[1]]
                gap = (
                    p.squared(a, centers[1])
                    + p.squared(b, centers[0])
                    - p.squared(a, centers[0])
                    - p.squared(b, centers[1])
                )
                wins.append(gap > p.TOL)
                for i, z in enumerate([a, b]):
                    hit, _ = p.classify(z, centers.swapaxes(0, 1))
                    single.append(hit == i)
                yield dict(
                    problem=problem,
                    variant=change,
                    group=g,
                    stat="assignment_margin",
                    n=1,
                    **interval(gap),
                )
            for stat, items in (("assigned", wins), ("correct", single)):
                yield dict(
                    problem=problem,
                    variant=change,
                    group="all",
                    stat=stat,
                    n=len(items),
                    **interval(np.sum(items, axis=0)),
                )


def consistency(rows, plan):
    """Independent array formulation of point estimates in the original forecast and choice code."""
    for row in plan:
        target = row["method"]
        for stat in ("mae", "gain", "regret"):
            if row[stat] is None or (target == "hindsight" and stat == "regret"):
                continue
            hits = [
                r
                for r in rows
                if r["direction"] == row["direction"]
                and r["measure"] == stat
                and r["policy"] == target
            ]
            if len(hits) != 1 or abs(row[stat] - hits[0]["estimate"]) > 1e-8:
                raise ValueError("Inconsistent tuning check")
