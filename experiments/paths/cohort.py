"""Conditional sensitivity to cohort composition, probe budget and reference scale."""

from functools import cache
from itertools import combinations, permutations

import numpy as np

from experiments.alignment.data import encode

from . import classification as clf
from . import crossfit, lengths
from . import data as d
from . import geometry as g
from . import predictors as p
from .statistics import number, numbers

ORDERS = np.array(list(permutations(range(4))))
SUBSAMPLES = (1, 4, 16, 48, 96)
TRIALS = 4096
LARGE = 1_000_000


def counts(ids, n):
    z = np.zeros((len(ids), n), dtype=np.int32)
    np.add.at(z, (np.arange(len(ids))[:, None], ids), 1)
    return z


@cache
def repeated(n):
    if n == 96:
        labels = np.arange(n) // 24 * 2 + crossfit.folds()
    elif n == 48:
        labels = np.arange(n) // 12
    else:
        raise ValueError("Unrecognized panel")
    groups = np.array([np.flatnonzero(labels == i) for i in sorted(set(labels))])
    if groups.shape != (n // 12, 12):
        raise ValueError("Wrong stratum")
    rng = np.random.default_rng(d.SEED)
    z = rng.integers(12, size=(d.BOOT, n // 12, 12))
    return counts(groups[np.arange(n // 12)[:, None], z].reshape(d.BOOT, n), n)


@cache
def budgets(n):
    idx = np.random.default_rng(d.SEED + 1).random((TRIALS, n)).argsort(axis=1)
    return {k: counts(idx[:, :k], n) for k in SUBSAMPLES if k <= n}


def scores(pred, refs):
    """Each estimate has axes problem, target label, candidate label."""
    for (kind, part, group), z in crossfit.read(refs):
        if part != "assigned" or kind == "size":
            continue
        x = z[:, :, :, :4]
        j = crossfit.DESIGNS[kind][0].index(group)
        yield ("shared", group, "same"), x[..., j, :], None
        if kind == "recipe":
            yield ("shared", group, "other"), np.delete(x, j, axis=-2).sum(-2) / 2, None
    for t in p.OWN:
        q = pred[t]
        rest = [t.names.index(j) for j in ("base", "label160", "norm160")]
        yield (
            ("repeat", t.group, t.model),
            q[:, :, :, [t.names.index(j) for j in p.CLASSES]],
            q[:, :, :, rest],
        )


def independent(x):
    return np.trace(clf.vote(x), axis1=-2, axis2=-1)


def assign(x):
    scores = x[..., np.arange(4), ORDERS].sum(-1)
    best = scores == scores.max(-1, keepdims=True)
    hits = (best @ (np.arange(4) == ORDERS).sum(-1)) / best.sum(-1)
    margin = scores[..., 0] - scores[..., 1:].max(-1)
    return hits, margin


def evaluate(z, other):
    n = len(z)
    # Half-integer scores can arise when averaging the two other reference sizes.
    val = clf.vote(z)
    correct = np.trace(val.sum((1, 2, 4)), axis1=1, axis2=2) / (
        4 * z.shape[1] * z.shape[2] * z.shape[4]
    )
    weights = repeated(n)
    rate = correct.mean()
    lo, hi = np.quantile(weights @ correct / n, [0.025, 0.975])
    # Accumulate exact integer multiples of 1/2 before centering or finding ties.
    first = z.sum((1, 2, 4))
    y = first.sum(0)
    balanced, margin = assign(y)
    raw = independent(y)
    centered = independent(4 * y - y.sum(0))
    omit = [independent(3 * y - y.sum(0) + row) for row in y]
    further = "" if other is None else number(independent(3 * y - other.sum((0, 1, 2, 3, 4))))
    z_b = (weights @ first.reshape(n, -1)).reshape(-1, 4, 4)
    _, gaps = assign(z_b)
    den = 1e8 * n * z.shape[1] * z.shape[2] * z.shape[4]
    quant = (
        number(rate),
        *numbers([lo, hi, raw, centered, balanced, margin / den, np.mean(gaps > 0), *omit]),
        further,
    )
    by_n = []
    for size, b in budgets(n).items():
        a = (b @ first.reshape(n, -1)).reshape(-1, 4, 4)
        y0 = independent(a)
        y1 = independent(4 * a - a.sum(1, keepdims=True))
        b0, m = assign(a)
        by_n.append((size, *numbers([y0.mean(), y1.mean(), b0.mean(), np.mean(m > 0)])))
    return quant, by_n


def distance_rows(out, rate):
    def average(grams, labels, draws):
        n = len(labels)
        values = []
        for i, j in combinations(range(n), 2):
            # The third block simply lets us reuse the same two-sample U statistic.
            z = g.take(grams, g.indexed((labels[i], labels[j], labels[i]), draws, keep=(0, 1)))
            values.append(g.distances(z)[..., 0].mean() * 100)
        return np.mean(values)

    op = d.OPUS[0]
    sep = average(d.read(op, out)[:, :, :, 0], range(2, 6), 2)
    vals = []
    for obj in d.QWEN:
        if obj.name != "initial":
            continue
        have = [obj.models.index(v) for v in p.CLASSES]
        m = average(d.read(obj, out)[:, :, :, 0], have, 4)
        vals.append((obj.group, m))
    for name, level in [("opus", sep), *vals, ("pooled", np.mean([q for _, q in vals]))]:
        weight = (level / sep) ** 0.5 if 0 <= level <= sep else np.nan
        yield (name, *numbers((level, weight, 0.25 + weight * (rate - 0.25))))


def precise(x, seed, draws=LARGE, adjust=clf.FAMILY):
    """Extend the original percentile bootstrap stream without keeping every replicate."""
    n, k = x.shape
    if n % 4 != 0:
        raise ValueError("Unequal topics")
    rng = np.random.default_rng(seed)
    h = n // 4
    tail = 0.025 / adjust * (draws - 1)
    keep = int(tail) + 2
    low = high = np.empty((0, k))
    labels = np.arange(4)[None, :, None] * h
    for start in range(0, draws, 8192):
        b = min(draws - start, 8192)
        ids = rng.integers(h, size=(b, 4, h)) + labels
        data = (counts(ids.reshape(b, n), n) / n) @ x
        low = np.partition(np.vstack((low, data)), keep - 1, axis=0)[:keep]
        high = np.partition(np.vstack((high, data)), -keep, axis=0)[-keep:]
    a = tail - int(tail)

    def pick(y):
        q = np.sort(y, axis=0)
        return (1 - a) * q[-2] + a * q[-1]

    return pick(low), -pick(-high)


def decisions(pred):
    for n in (48, 96):
        columns = []
        ids = []
        for t in clf.DIRECT:
            if t.shape[0] != n:
                continue
            z = clf.pair(pred[t])
            columns.append((z[..., 1] - z[..., 0]).mean((1, 2, 4)) / 1e8)
            ids.extend([(*t.lead, name) for name in t.names])
        x = np.column_stack(columns)
        lo, hi = precise(x, d.SEED + n)
        for key, left, right in zip(ids, lo, hi, strict=True):
            tag = "student" if left > 0 else "merge" if right < 0 else "abstain"
            yield (*key, LARGE, *numbers((left, right)), tag)


def tables(out=d.OUT):
    pred = p.read(out)
    main = []
    budget = []
    per_reply = {}
    for key, z, ref in scores(pred, out):
        q, by_n = evaluate(z, ref)
        main.append((*key, *q))
        budget.extend([(*key, *row) for row in by_n])
        a = clf.vote(z)
        value = np.trace(a.mean((1, 2, 4)), axis1=1, axis2=2) / 4
        per_reply.setdefault((key[0], "opus" if key[1] == "opus" else key[2]), []).append(value)
    for k, vals in per_reply.items():
        y = np.mean(vals, axis=0)
        summary = (y.mean(), *np.quantile(repeated(len(y)) @ y / len(y), [0.025, 0.975]))
        yield "precision", (*k, *numbers(summary))
    for key, rows in [
        ("cohort", main),
        ("budget", budget),
        ("scale", distance_rows(out, per_reply["shared", "opus"][0].mean())),
        ("tails", decisions(pred)),
        ("lengths", lengths.rows(out)),
    ]:
        for row in rows:
            yield key, row


def reports(out=d.OUT):
    headers = {
        "cohort": (
            "panel group ref rate low high raw centered joint margin stable "
            "no_mean no_sum no_unit no_adaptive external_center"
        ),
        "budget": "panel group ref problems raw centered joint stable",
        "precision": "panel ref rate low high",
        "scale": "group distance retain accuracy",
        "tails": "model panel group label resamples low high decision",
        "lengths": "group format sft dpo rl predicted correct",
    }
    store = {h: [] for h in headers}
    for name, row in tables(out):
        if len(row) != len(headers[name].split()):
            raise ValueError("Incorrect result width")
        store[name].append(row)
    return {key + ".csv": encode(v.split(), store[key]) for key, v in headers.items()}
