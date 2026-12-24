"""Equal-duration target matching, with and without knowing the label balance."""

import numpy as np

from experiments.weighting.data import CAPS

from . import ancillary as extra
from . import data as d
from . import geometry as g
from .statistics import interval, number, numbers, resample, suites

REFERENCES = ("same", "other")
POSITIONS = ("all", "distinct")
PAIRINGS = (
    ("42", 0, 1),
    ("43", 2, 3),
    ("44", 4, 5),
    ("unit_constant", 0, 7),
    ("unit_frozen", 0, 8),
    ("constant_adaptive", 7, 1),
    ("frozen_adaptive", 8, 1),
)


def pool(sim):
    """Reduce (...,target size, target, reference size) into two reference conditions."""
    matched = np.stack([sim[..., i, :, i] for i in range(3)], axis=-2)
    return np.stack([matched, (sim.sum(-1) - matched) / 2], axis=-3)


def correctness(y):
    """One cap. Shape is (question, size, model, draw position)."""
    n = y.shape[-1]
    refs = y[:, :, -2:, :]
    targets = y[:, :, :-2, :]
    ydiff = refs[:, :, 1, :] - refs[:, :, 0, :]
    term = refs.sum(-1)
    term = term * (term - 1) / (n * (n - 1))
    bias = term[:, :, 0] - term[:, :, 1]
    cross = targets.mean(-1)[..., None] * ydiff.mean(-1)[:, None, None, :]
    diag = np.einsum("qild,qjd->qilj", targets, ydiff) / n
    off = (n * cross - diag) / (n - 1)
    return np.stack([pool(2 * z + bias[:, None, None, :]) for z in (cross, off)], axis=1)


def paired_products(y):
    """Separate the mean-rate term from within-suite alignment, keeping draw positions."""
    n = y.shape[-1]
    ref = y[:, :, -1] - y[:, :, -2]
    delta = np.stack([y[:, :, b] - y[:, :, a] for _, a, b in PAIRINGS], axis=2)

    def multiply(x, v):
        pairs = x.mean(-1)[..., None] * v.mean(-1)[:, None, None, :]
        diag = np.einsum("qild,qjd->qilj", x, v) / n
        return np.stack([pool(2 * z) for z in (pairs, (n * pairs - diag) / (n - 1))])

    avg = multiply(delta.mean(0, keepdims=True), ref.mean(0, keepdims=True))[:, 0]
    raw = multiply(delta, ref).mean(1)
    return np.stack([raw, avg, raw - avg]), delta.mean((0, 3)), ref.mean((0, 2))


def grade_margins(out):
    components = []

    def blocks():
        for suite, x in extra.bits(out):
            components.append([paired_products(z) for z in x])
            yield suite, np.stack([correctness(z) for z in x], axis=1)

    gaps = 100 * suites(blocks())
    pieces, q, r = (
        np.mean(np.array([[row[k] for row in per_cap] for per_cap in components]), axis=0)
        for k in range(3)
    )
    totals = pool(2 * q[..., None] * r[:, None, None, :])
    observed = np.stack([gaps[0, ..., b] - gaps[0, ..., a] for _, a, b in PAIRINGS], axis=-1)
    if not np.allclose(pieces[:, 0] * 100, observed, atol=1e-10, rtol=0):
        raise ValueError("Pair scores disagree")
    return gaps, pieces * 100, totals * 100


def text_margins(out):
    for name, x in extra.cross(out):
        # Target and reference use the exact same question and prompt.
        cross = x.mean((1, 2))
        bias = []
        for size, panel in enumerate(p for p in d.QWEN if p.name == name):
            matrix = d.read(panel, out)

            def within(z, p=panel, matrix=matrix):
                block = g.take(matrix, g.indexed([z], p.draws))
                return (block.mean(axis=(1, 2, -2, -1)) * p.draws - 1) / (p.draws - 1)

            bias.append(within(4) - within(6))
            for u, b in enumerate((3, 5)):
                for v, c in enumerate((4, 6)):
                    pair = g.take(matrix, g.indexed([b, c], 4))
                    cross[:, :, size, size, u, v] = pair[..., :4, 4:].mean(axis=(1, 2, -2, -1))
        match = (
            2 * (cross[..., 1] - cross[..., 0]).swapaxes(-1, -2)
            + np.stack(bias, axis=-1)[:, :, None, None, :]
        )
        yield name, resample(pool(match)) * 100


def sign(x):
    return 1 if x > 1e-10 else -1 if x < -1e-10 else 0


def classify(x):
    return {-1: "unit", 0: "tie", 1: "adaptive"}[sign(x)]


def results(out):
    individual, paired, summary, baselines = [], [], [], []

    def log(key, values):
        ok = 0
        calls = 0
        wrong = 0
        pairs = 0
        n = values.shape[-1]
        for group, size in enumerate(d.SIZES):
            data = values[:, group]
            for i in range(n):
                label = extra.CODES[i]
                score, lo, hi = interval(data[:, i], 6)
                chosen = classify(score)
                decision = chosen if lo > 0 or hi < 0 else "abstain"
                if i < 6:
                    hit = chosen == ("adaptive" if i % 2 else "unit")
                    ok += int(hit)
                    calls += int(decision != "abstain")
                    wrong += int(decision != "abstain" and not hit)
                individual.append((*key, size, label, *numbers((score, lo, hi)), chosen, decision))
            for role, a, b in PAIRINGS:
                if max(a, b) >= n:
                    continue
                gap, lo, hi = interval(data[:, b] - data[:, a], 3)
                if role in ("42", "43", "44"):
                    pairs += int(sign(gap) > 0)
                paired.append((*key, size, role, *numbers((gap, lo, hi)), sign(gap)))
        false = sum(classify(v) == "adaptive" for v in values[0, :, 7:].flat)
        count = 3 * min(6, n)
        summary.append((*key, ok, count, calls, wrong, pairs, count // 2, false, 3 * max(0, n - 7)))

    for name, sims in text_margins(out):
        for v, j in np.ndindex(2, 2):
            log(("text", name, d.VIEWS[v], REFERENCES[j]), sims[:, v, j])
    gaps, parts, total = grade_margins(out)
    for i, j, k in np.ndindex(2, 2, 2):
        key = ("correct", CAPS[i], POSITIONS[j], REFERENCES[k])
        log(key, gaps[:, i, j, k])
        for s, size in enumerate(d.SIZES):
            for m, (role, _, _) in enumerate(PAIRINGS):
                values = parts[i, :, j, k, s, m]
                baselines.append((*key, size, role, *numbers(values), number(total[i, k, s, m])))
    return individual, paired, summary, baselines
