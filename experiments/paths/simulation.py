"""Post hoc resampling of the two empirical replies per exact Opus request."""

import argparse
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

from experiments.alignment.data import encode

from . import data as d
from . import geometry as g

REPETITIONS = 1000
SEED = 2026122407
HEADER = (
    "panel",
    "subset_size",
    "specific_fraction",
    "replicates",
    "mean_score",
    "sd_score",
    "passes",
    "rate",
)
FILE = "simulation.csv"


def indices(k):
    """Lookup table for the signed orientation of an ordered tuple of observations."""
    subsets = np.asarray(list(combinations(range(8), k)))
    rank = np.zeros(8**k, dtype=int)
    orientation = np.zeros(8**k, dtype=np.int8)
    for p in permutations(range(k)):
        idx = subsets[:, p] @ (8 ** np.arange(k))
        rank[idx] = np.arange(len(subsets))
        orientation[idx] = (-1) ** sum(p[i] > p[j] for i, j in combinations(range(k), 2))
    return subsets, rank, orientation


def signs(grams, k):
    """Compute every distinct minor once per prompt. Repeated rows/columns give zero."""
    subsets, rank, orientation = indices(k)
    n = len(subsets)
    bank = np.empty((len(grams), n, n), dtype=np.int8)
    for start in range(0, len(grams), 4):
        x = grams[start : start + 4]
        mat = x[:, subsets[:, None, :, None], subsets[None, :, None, :]]
        z = g.canonical_det(mat)
        bank[start : start + len(x)] = np.where(np.abs(z) > 1e-10, np.sign(z), 0)
    if not np.array_equal(bank, bank.swapaxes(1, 2)):
        raise ValueError("Orientation-dependent ties")
    return rank, orientation, bank


def score(table, ids, k):
    """Reconstruct the split average using symmetry under transposition."""
    rank, orient, bank = table
    values = np.zeros(ids.shape[:2], dtype=np.int16)
    count = 0
    prompt = np.arange(ids.shape[1])
    for versions in combinations(range(4), k):
        for split in product((0, 1), repeat=k - 1):
            left = 2 * np.array(versions) + np.asarray((0, *split))
            code1 = ids[..., left] @ (8 ** np.arange(k))
            code2 = ids[..., left ^ 1] @ (8 ** np.arange(k))
            values += bank[prompt, rank[code1], rank[code2]] * orient[code1] * orient[code2]
            count += 1
    return values / count


def simulate(x, k, rng, repeats=REPETITIONS, *, fourth=False):
    """Use common random numbers across the five mixtures, anew for every panel and k."""
    table = signs(x.reshape(-1, 8, 8), k)
    all_means = []
    all_e = []
    for first in range(0, repeats, 20):
        n = min(20, repeats - first)
        shape = (n, len(x) * 6, 8)
        source = rng.integers(k - 1, size=shape)
        if fourth:
            if k != 4:
                raise ValueError("Fourth label needs k=4")
            source[..., :6] = np.arange(6) // 2
        coin = rng.integers(4, size=shape)
        draw = rng.integers(2, size=shape)
        means, e = [], []
        for h in range(5):
            picks = 2 * np.where(coin < h, np.arange(8) // 2, source) + draw
            z = score(table, picks, k).reshape(n, len(x), 6).mean(-1)
            means.append(z.mean(1))
            e.append([g.evalue(row) for row in z])
        all_means.append(np.stack(means))
        all_e.append(np.stack(e))
    return np.concatenate(all_means, axis=1), np.concatenate(all_e, axis=1)


def results(out=d.OUT):
    d.verify(out)
    rng = np.random.default_rng(SEED)
    for p in d.OPUS[:2]:
        x = d.read(p, out)[:, :, :, 0, -8:, -8:]
        for k in (3, 4):
            means, es = simulate(x, k, rng)
            for j, values in enumerate(means):
                hit = int((es[j] >= 80).sum())
                yield (
                    p.name,
                    k,
                    j / 4,
                    REPETITIONS,
                    f"{values.mean():.8f}",
                    f"{values.std(ddof=1):.8f}",
                    hit,
                    hit / REPETITIONS,
                )


def boundary(out=d.OUT):
    """Only the last label varies. Other sources are held fixed throughout."""
    rng = np.random.default_rng(241220261)
    for p in d.OPUS[:2]:
        x = d.read(p, out)[:, :, :, 0, -8:, -8:]
        means, es = simulate(x, 4, rng, fourth=True)
        for j, values in enumerate(means):
            hit = int((es[j] >= 80).sum())
            yield (
                p.name,
                4,
                j / 4,
                REPETITIONS,
                f"{values.mean():.8f}",
                f"{values.std(ddof=1):.8f}",
                hit,
                hit / REPETITIONS,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    p.add_argument("--inputs", type=Path, default=d.OUT)
    args = p.parse_args()
    table = encode(HEADER, results(args.inputs))
    if args.export:
        with args.export.open("xb") as stream:
            stream.write(table)
    elif (d.OUT / FILE).read_bytes() != table:
        raise ValueError("Simulation mismatch")
    print("Verified simulation" if not args.export else "Exported simulation")


if __name__ == "__main__":
    main()
