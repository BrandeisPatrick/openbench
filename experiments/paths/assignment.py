"""What does the best assignment depend on? Conditional sensitivity with fixed scores."""

import csv
import gzip
import json
from functools import cache
from itertools import permutations, product

import numpy as np

from experiments.alignment.data import encode

from . import classification as clf
from . import data as d
from . import robustness, stages
from . import stage_transfer as tr
from .statistics import number, numbers

ORDERS = np.array(list(permutations(range(3))))
FIELD = (
    "task engine group subset units each replies hits individual correct constrained prediction "
    "best gap swap12 swap13 swap23 unique share"
)
ORDER_FIELD = "group fold source_order target_order predicted correct"


@cache
def weights(n):
    """Fixed-fold perturbation. Preserve counts in topics and training folds."""
    if n not in (24, 48):
        raise ValueError("Template count")
    rng = np.random.default_rng(d.SEED + n)
    indices = (
        rng.integers(6, size=(d.BOOT, n // 6, 6)) + 6 * np.arange(n // 6)[None, :, None]
    ).reshape(d.BOOT, n)
    u = np.zeros((d.BOOT, n))
    np.add.at(u, (np.arange(d.BOOT)[:, None], indices), 1)
    return u / n


def summarize(lead, counts, reps, values):
    n = len(values)
    lists = [("all", np.ones(n, dtype=bool))]
    if n == 48:
        lists.extend([("first", np.arange(n) % 12 < 6), ("second", np.arange(n) % 12 >= 6)])
    scores = values[:, np.arange(3), ORDERS].sum(-1) / (3 * reps * 1e8)
    for tag, index in lists:
        total = values[index].sum(0)
        q = clf.vote(total)
        match, assign = clf.assign(total)
        by_order = scores[index].mean(0)
        gaps = by_order[0] - by_order[1:]
        hits = counts[index].sum()
        size = int(index.sum())
        support = ""
        if tag == "all":
            m = weights(n) @ (scores[:, 0:1] - scores[:, 1:])
            support = number((m.min(-1) > 1e-13).mean())
        yield (
            *lead,
            tag,
            size,
            reps,
            3 * size * reps,
            number(hits),
            number(hits / (3 * size * reps)),
            *numbers([np.trace(q), match]),
            clf.names(q),
            assign,
            *numbers((gaps.min(), gaps[1], gaps[4], gaps[0])),
            int(gaps.min() > 1e-13),
            support,
        )


def transfer(folder):
    with gzip.open(folder / tr.SCORES, "rt", newline="") as f:
        data = csv.reader(f)
        if next(data) != list(tr.HEADER):
            raise ValueError("Stage transfer columns")
        for group, engine, part in product(stages.GROUPS, tr.ENGINES, stages.PARTS):
            reps = 72 if part == "work" else 1152
            count = np.empty((24, 3), dtype=np.int64)
            z = np.empty((24, 3, 3), dtype=np.int64)
            for i, j in np.ndindex(24, 3):
                r = next(data)
                if r[:6] != [group, engine, part, str(i), str(j), str(reps)]:
                    raise ValueError("Stage transfer order")
                count[i, j] = int(r[6])
                z[i, j] = r[7:]
            if count.min() < 0 or count.max() > 12 * reps:
                raise ValueError("Invalid choices")
            yield from summarize((part, engine, group), count / 12, reps, z)
        if next(data, None) is not None:
            raise ValueError("Extra stage observations")


def length_rows(folder):
    with gzip.open(folder / tr.LENGTHS, "rt", newline="") as f:
        data = csv.reader(f)
        if next(data) != list(tr.LEN):
            raise ValueError("Changed length columns")
        z = {}
        for group in stages.GROUPS:
            vals = np.empty((48, 3), dtype=np.int64)
            for i, j in np.ndindex(48, 3):
                r = next(data)
                if r[:3] != [group, str(i), str(j)]:
                    raise ValueError("Changed length order")
                vals[i, j] = int(r[-1])
            if vals.min() < 0:
                raise ValueError("Negative length")
            z[group] = vals
        if next(data, None) is not None:
            raise ValueError("Unexpected length records")
    for current, other in permutations(stages.GROUPS):
        for i in (0, 1):
            test = (np.arange(48) % 12 // 6) == i
            src = z[other][~test].sum(0)
            target = z[current][test].sum(0)
            if len(set(src)) != 3 or len(set(target)) != 3:
                raise ValueError("Unexpected length tie")
            a = src.argsort()
            b = target.argsort()
            predicted = a[b.argsort()]
            yield (
                current,
                i,
                *("|".join(map(str, x)) for x in (a, b, predicted)),
                int((predicted == np.arange(3)).sum()),
            )


def tables(out=d.OUT):
    if tr.metadata(out) != json.loads((out / tr.META).read_text()):
        raise ValueError("Changed transfer data")
    ratings = []
    for (study, engine, group, cond), count, reps, z in robustness.read(out):
        if z.shape[-1] == 3 and cond == "unseen":
            ratings.extend(summarize((study, engine, group), count, reps, z))
    ratings.extend(transfer(out))
    return {
        "assignment.csv": encode(FIELD.split(), ratings),
        "length_order.csv": encode(ORDER_FIELD.split(), length_rows(out)),
    }
