"""Grade-only replication. Equal suite weights, unchanged model roster at both caps."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.evidence.routing.aggregate import compressed
from experiments.identify import design as spec
from experiments.identify import records
from experiments.weighting import data as source

from . import data as d
from .statistics import suites

NAMES = ("base", "merge_avg", "merge_ta1", "s_route", "s_route160", "s_mdnorm", "s_mdnorm160")
PAIRS = ((0, 1), (1, 2), (0, 2))
LINKS = tuple(
    (i, j) for block in d.RECIPES.values() for a, b in PAIRS for i, j in [(block[a], block[b])]
)
OVERLAP = "overlap.csv.gz"
META = "grade_inputs.json"
HEADER = ("size", "suite", "cap", "item", *(f"{NAMES[a]}_{NAMES[b]}" for a, b in LINKS))


def metadata(folder):
    return {
        "data": source.URL,
        "source_sha256": source.SOURCE_HASH,
        "credit": "Xin Li et al. (2026), Beyond Teacher Assignment. CC BY 4.0, "
        "https://creativecommons.org/licenses/by/4.0/. "
        "We computed counts of jointly correct replies in equal draw positions.",
        "counts": d.digest(spec.RESULTS / records.RAW),
        "overlap": d.digest(folder / OVERLAP),
    }


def export(repo, folder):
    source.read_source(repo)

    def rows():
        for size in spec.SIZES:
            for domain, (n, m) in spec.SUITES.items():
                for cap in spec.CAPS:
                    scores = []
                    for role in NAMES:
                        name = spec.model(size, role)
                        path = (
                            repo
                            / "reproduce/data/scores"
                            / domain
                            / f"cap{cap}"
                            / (name + ".jsonl")
                        )
                        vals = sorted(
                            (p["id"], p["input_sha256"], p["correct"])
                            for p in map(json.loads, path.read_text().splitlines())
                        )
                        scores.append(np.array([list(v[-1]) for v in vals], dtype=np.int64))
                    z = np.stack(scores)
                    if z.shape != (len(NAMES), n, m):
                        raise ValueError("Wrong grade layout")
                    counts = [np.sum(z[a] * z[b], axis=-1) for a, b in LINKS]
                    for i, c in enumerate(zip(*counts, strict=True)):
                        yield (size, domain, cap, i, *c)

    folder.mkdir(parents=True, exist_ok=True)
    if (folder / OVERLAP).exists() or (folder / META).exists():
        raise ValueError("Use a fresh destination")
    compressed(folder / OVERLAP, HEADER, rows())
    (folder / META).write_text(json.dumps(metadata(folder), sort_keys=True, indent=2) + "\n")


def squared(x, y, common, m):
    """Squared difference between pass probabilities. Both readings omit self-pairs."""
    if np.any((common > np.minimum(x, y)) | (common < np.maximum(x + y - m, 0))):
        raise ValueError("Impossible overlap of passing positions")
    within = (x * (x - 1) + y * (y - 1)) / (m * (m - 1))
    return np.stack(
        [within - 2 * x * y / m**2, within - 2 * (x * y - common) / (m * (m - 1))], axis=1
    )


def load(folder=d.OUT):
    if metadata(folder) != json.loads((folder / META).read_text()):
        raise ValueError("Changed grade counts")
    names, data = records.read_grades(spec.RESULTS / records.RAW)
    arrays = {}
    with gzip.open(folder / OVERLAP, "rt", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != list(HEADER):
            raise ValueError("Grade columns")
        for size in spec.SIZES:
            ids = [names.index(spec.model(size, role)) for role in NAMES]
            for domain, (n, m) in spec.SUITES.items():
                for j, cap in enumerate(spec.CAPS):
                    indices = np.empty((n, len(LINKS)), dtype=np.int64)
                    for i in range(n):
                        row = next(rows)
                        if row[:4] != [size, domain, str(cap), str(i)]:
                            raise ValueError("Changed pairing")
                        indices[i] = [int(v) for v in row[4:]]
                    scores = data[domain][:, j, 0][:, ids]
                    dist = [
                        squared(scores[:, a], scores[:, b], indices[:, k], m)
                        for k, (a, b) in enumerate(LINKS)
                    ]
                    arrays[size, domain, cap] = np.stack(dist, axis=-1).reshape(n, 2, 3, 3)
        if next(rows, None) is not None:
            raise ValueError("Trailing records")
    return arrays


def estimates(folder=d.OUT):
    """Return means and paired resamples for [cap, position rule, size, path, distance]."""
    values = load(folder)

    def blocks():
        for domain in spec.SUITES:
            yield (
                domain,
                np.stack(
                    [
                        np.stack([values[s, domain, c] for s in spec.SIZES], axis=2)
                        for c in spec.CAPS
                    ],
                    axis=1,
                ),
            )

    return 100 * suites(blocks())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.repo, args.out)
