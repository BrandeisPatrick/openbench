"""Test the separate MATH-500 measurements and a limited 150-question budget."""

import csv
import itertools
import json
import subprocess

import numpy as np

from experiments.evidence.routing.aggregate import plain

from . import companions, predict
from . import design as d
from .specificity import ADAPT, UNIT, interval

PLAN = "1c30c9c74f5c3b7b654e7b98dcec1fdd7aecce0f"
PLAN_HASH = "ad2041f224f5232a492b7f212793714f42e428dc834e48ff443bde5d87c3fdb5"
SOURCE = "d498a2a359000134aec95b9f566647ec8406849e"
MATH = "math_counts.csv"
MATH_KEYS = [d.model(s, r) for s in d.SIZES for r in ("base", "s_singlemath", UNIT[0], ADAPT[0])]


def convert(repo, file):
    """Adapt only numeric counts, omitting the catalog and all identifiers."""
    name = "reproduce/data/math500"
    tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD:" + name], cwd=repo, text=True
    ).strip()
    if tree != SOURCE or subprocess.check_output(
        ["git", "status", "--porcelain", "--", name], cwd=repo
    ):
        raise ValueError("Use unmodified MATH-500 records at the specified revision")
    out = []
    order = None
    for cap in d.CAPS:
        cols = []
        for m in MATH_KEYS:
            path = repo / name / f"cap{cap}" / (m + ".jsonl")
            records = [json.loads(line) for line in path.read_text().splitlines()]
            ids = [r["id"] for r in records]
            if len(ids) != 500 or len(set(ids)) != 500 or (order is not None and ids != order):
                raise ValueError("Unmatched item order")
            order = ids
            for r in records:
                if r["n"] != 16 or len(r["correct"]) != 16 or set(r["correct"]) - {"1", "0"}:
                    raise ValueError("Invalid grade")
            cols.append([r["correct"].count("1") for r in records])
        out.extend((cap, i, *row) for i, row in enumerate(zip(*cols, strict=True)))
    plain(file, ["cap", "item", *MATH_KEYS], out)


def read(file, boot=d.BOOT):
    with file.open(newline="") as fp:
        reader = csv.reader(fp)
        if next(reader) != ["cap", "item", *MATH_KEYS]:
            raise ValueError("Changed grade labels")
        a = np.empty((500, len(MATH_KEYS), 2))
        for c, cap in enumerate(d.CAPS):
            for i in range(500):
                row = next(reader, [])
                if len(row) != 14 or row[:2] != [str(cap), str(i)]:
                    raise ValueError("Missing problem")
                a[i, :, c] = [int(v) for v in row[2:]]
        if a.max() > 16 or a.min() < 0 or next(reader, None) is not None:
            raise ValueError("Bad MATH-500 scores")
    rng = np.random.default_rng(d.SEED + 3)
    w = rng.multinomial(500, np.full(500, 1 / 500), size=boot)
    means = np.vstack([np.ones(500), w]) @ a.reshape(500, -1)
    return means.reshape(boot + 1, len(MATH_KEYS), 2) * 100 / (16 * 500)


def ordered(diff, template):
    """Classify the nearest sign; a zero template is uninformative."""
    prototypes = np.stack([-template, np.zeros_like(template), template], axis=1)
    labels, _ = predict.classify(diff[:, None], prototypes[:, :, None])
    return labels - 1


def math_checks(path, names, grades):
    third = read(path, len(grades) - 1)
    subset = [names.index(m) for m in MATH_KEYS]
    levels = {
        "aime": np.take(grades[:, :, :, 0, :2], subset, axis=1).mean(axis=-1),
        "math500": third,
    }

    def score(points, size, role, cap):
        return points[:, MATH_KEYS.index(d.model(size, role)), cap]

    detail = []
    summary = []
    for c, train, test, anchor in itertools.product(
        range(2), levels, levels, ("none", "base", "s_singlemath")
    ):
        s = []
        m = []
        for a, b in itertools.combinations(d.SIZES, 2):
            (source,) = set(d.SIZES) - {a, b}
            t = score(levels[train], source, ADAPT[0], c) - score(levels[train], source, UNIT[0], c)
            adjust = (
                0
                if anchor == "none"
                else score(levels[test], b, anchor, c) - score(levels[test], a, anchor, c)
            )
            for j, k in itertools.product(range(2), repeat=2):
                v = score(levels[test], b, (UNIT, ADAPT)[k][0], c) - score(
                    levels[test], a, (UNIT, ADAPT)[j][0], c
                )
                pred = ordered(v - adjust, t)
                hit = pred == (k - j)
                (s if j == k else m).append(hit)
                detail.append(
                    dict(
                        cap=d.CAPS[c],
                        train=train,
                        test=test,
                        reference=anchor,
                        size0=a,
                        size1=b,
                        source=source,
                        left=j,
                        right=k,
                        actual=k - j,
                        predicted=int(pred[0]),
                        bootstrap_correct=float(hit[1:].mean()),
                    )
                )
        summary.append(
            dict(
                cap=d.CAPS[c],
                train=train,
                test=test,
                reference=anchor,
                same=int(np.sum(s, axis=0)[0]),
                switched=int(np.sum(m, axis=0)[0]),
                n=12,
                **interval(np.sum(s + m, axis=0)),
            )
        )
    return detail, summary


def budget(names, raw, tokens, grades, lengths, example):
    """Simulate only test-side measurements; training profiles retain all source outputs."""
    roles, panels, vals, keep = example
    rng = np.random.default_rng(d.SEED + 4)
    n = vals.shape[1]
    extra = np.empty((len(panels), n, 3, 6))
    indexes = [names.index(d.model(s, companions.PRIMARY)) for s in d.SIZES]
    amount = np.empty((n, len(names), 6))
    for j, (s, (_, draws)) in enumerate(d.SUITES.items()):
        source = raw[s][:, 0, 0][:, indexes].astype(int)
        q = source[keep[s]]
        for i, (k, _) in enumerate(panels):
            v = q if k is None else rng.hypergeometric(q, draws - q, k)
            extra[i, :, :, j] = v.mean(axis=1) * (100 / (k or draws))
        for block in range(0, n, 100):
            pos = keep[s][block : block + 100]
            amount[block : block + len(pos), :, j] = tokens[s][:, 0][pos].mean(axis=1) / draws
    views = [(i, label, "accuracy") for i, (_, label) in enumerate(panels)]
    views.append((len(panels) - 1, "all", "combined"))

    def train_vector(size, role, view):
        idx = names.index(d.model(size, role))
        a = grades[0, idx, 0, 0]
        return a if view == "accuracy" else np.concatenate([a, np.log(lengths[0, idx, 0])])

    def probe(size, role, view, i):
        if role == "none":
            return 0.0
        z = d.SIZES.index(size)
        a = (
            extra[i, :, z]
            if role == companions.PRIMARY
            else vals[i, :, z * len(roles) + roles.index(role)]
        )
        if view == "accuracy":
            return a
        return np.column_stack([a, np.log(amount[:, names.index(d.model(size, role))])])

    for i, label, view in views:
        for anchor in ("none", "base", companions.PRIMARY):
            same = []
            switched = []
            for a, b in itertools.combinations(d.SIZES, 2):
                (train,) = set(d.SIZES) - {a, b}
                centers = [
                    np.mean([train_vector(train, r, view) for r in group], axis=0)
                    for group in (UNIT, ADAPT)
                ]
                t = (centers[1] - centers[0]).reshape(-1, 6)
                scale = np.sqrt(np.sum(t * t, axis=1, keepdims=True))
                z = (t / scale).ravel()
                prototypes = np.stack([-z, np.zeros_like(z), z])
                base = probe(b, anchor, view, i) - probe(a, anchor, view, i)
                for left, right, seed in itertools.product(range(2), range(2), range(3)):
                    target0 = probe(a, (UNIT, ADAPT)[left][seed], view, i)
                    target1 = probe(b, (UNIT, ADAPT)[right][seed], view, i)
                    v = (target1 - target0 - base).reshape(n, -1, 6) / scale
                    pred, _ = predict.classify(v.reshape(n, -1), prototypes)
                    (same if left == right else switched).append(pred - 1 == right - left)
            perc = np.mean(same + switched, axis=0) * 100
            lo, hi = np.quantile(perc, [0.025, 0.975], method="inverted_cdf")
            yield dict(
                view=view,
                reference=anchor,
                items=150,
                draws=label,
                n=n,
                same=100 * float(np.mean(same)),
                switched=100 * float(np.mean(switched)),
                average=float(perc.mean()),
                low=float(lo),
                high=float(hi),
            )
