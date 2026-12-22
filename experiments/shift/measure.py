"""Reduce one matched situation to scores. The input text never leaves this step."""

import numpy as np

from experiments.evidence.routing import features as f

from . import design as d

EDGE = ("j", "no_prefix", "spec1", "spec2", *("part_" + t for t in d.TASKS))
LEVEL = (*("a_" + t for t in d.TASKS), "c")
WINDOW = ("middle", "left", "right", "excess", "persistence", "b", *("e_" + k for k in EDGE[1:]))


def dense(items):
    """Compress sparse vectors to the union of the coordinates observed for one situation."""
    columns = {}
    rows = []
    for vector in items:
        rows.append([(columns.setdefault(k, len(columns)), v) for k, v in vector.items()])
    a = np.zeros((len(rows), len(columns)))
    for i, row in enumerate(rows):
        for j, v in row:
            a[i, j] = v
    return a


class Situation:
    """Center only across tasks. Keep release, specification and draw separate."""

    def __init__(self, texts):
        texts = np.asarray(texts, dtype=object)
        if (
            texts.ndim != 4
            or texts.shape[1:] != (3, 2, 2)
            or not all(isinstance(v, str) for v in texts.flat)
        ):
            raise ValueError("Expected strings with shape (model,task,specification,draw)")
        self.n = n = len(texts)
        features = [f.features(x) for x in texts.flat]
        f.features.cache_clear()
        self.views = []
        self.agreement = np.zeros((n, 3))
        for view in range(3):
            x = dense([fs[view] for fs in features]).reshape(n, 3, 2, 2, -1)
            # Cosine between disjoint draws, then mean over specifications and views.
            self.agreement += (x[:, :, :, 0] * x[:, :, :, 1]).sum(-1).mean(-1) * (100 / 3)
            x -= x.mean(axis=1, keepdims=True)
            self.views.append(x)
        self.edges = {}

    def level(self, k):
        solve, code, rewrite = self.agreement[k]
        return np.array([solve, code, rewrite, rewrite - (solve + code) / 2])

    def edge(self, a, b):
        pair = tuple(sorted((a, b)))
        if pair in self.edges:
            return self.edges[pair]
        tasks, within = [], []
        for x in self.views:
            z = x[b] - x[a]
            u = z.mean(axis=2)
            tasks.append((50 / 3) * (u[:, 0] * u[:, 1]).sum(-1))
            within.append((50 / 3) * (z[:, :, 0] * z[:, :, 1]).sum(axis=(0, 2)))
        parts = np.mean(tasks, axis=0)
        result = np.array(
            [parts.sum(), np.mean(tasks[1:], axis=0).sum(), *np.mean(within, axis=0), *parts]
        )
        self.edges[pair] = result
        return result

    def alignment(self, a, b, c, e):
        """Polarize J to compare signed changes b-a and e-c on the same cases."""
        return (
            self.edge(a, e)[0] + self.edge(b, c)[0] - self.edge(a, c)[0] - self.edge(b, e)[0]
        ) / 2

    def window(self, a, b, c, e):
        first, middle, last = self.edge(a, b), self.edge(b, c), self.edge(c, e)
        excess = middle - (first + last) / 2
        persistence = self.edge(b, e)[0] - last[0]
        g, h, i, j = (self.level(x)[-1] for x in (a, b, c, e))
        signed = (i - h) - ((h - g) + (j - i)) / 2
        return np.array([middle[0], first[0], last[0], excess[0], persistence, signed, *excess[1:]])


def weights(n):
    if n <= 0 or n % 4:
        raise ValueError("Four balanced topics required")
    rng = np.random.default_rng(d.SEED)
    k = n // 4
    draws = rng.integers(k, size=(d.N_BOOT, 4, k))
    draws += np.arange(4)[None, :, None] * k
    counts = np.zeros((d.N_BOOT, n), dtype=np.int32)
    np.add.at(counts, (np.arange(d.N_BOOT)[:, None], draws.reshape(-1, n)), 1)
    return counts / n


def bootstrap(table, w, k=1):
    """One row per situation in topic order, one column per estimate."""
    table = np.asarray(table)
    if table.ndim != 2 or not np.isfinite(table).all() or k < 1:
        raise ValueError("Invalid score table")
    alpha = 0.025 / k
    samples = w @ table
    low, high = np.quantile(samples, [alpha, 1 - alpha], axis=0, method="linear")
    return np.stack((table.mean(axis=0), low, high), axis=1)


def omitted(table):
    """Average excluding each of four topics, holding the other topics equally weighted."""
    t = table.reshape(4, -1, *table.shape[1:]).mean(axis=1)
    return (t.sum(axis=0) - t) / 3
