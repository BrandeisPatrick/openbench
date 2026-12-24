"""Check the turn on two earlier tasks and on one-release comparisons."""

import argparse
import csv
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from experiments.alignment.data import encode
from experiments.evidence import aggregate, measure, rule, run

from . import ancillary
from . import data as d
from . import geometry as g
from .statistics import numbers, resample

INPUT = "stage_items.csv"
META = "stage_inputs.json"
MEASURES = ("text", "exact", "relaxed", "validity")
PARTS = ("test", "work")
GROUPS = ("tu", "ol")
LABELS = ("ab", "bc", "ac")
HEADER = (
    "group",
    "part",
    "template",
    *(v + "_" + m for v, m in product(MEASURES, LABELS)),
    "invalid_a",
    "invalid_b",
    "invalid_c",
)


def metadata(out):
    return {
        "archive": d.digest(aggregate.DEST / "provenance.json"),
        "measure": d.digest(aggregate.ROOT / "measure.py"),
        "protocol": d.digest(d.ROOT / "stages.md"),
        "source": d.digest(out / INPUT),
    }


def raw(folder, group):
    source = json.loads((aggregate.DEST / "provenance.json").read_text())["models"]
    text = {p: np.full((int(np.prod(rule.shape(p))), 3), None, dtype=object) for p in PARTS}
    cats = {p: np.empty((*text[p].shape, 2), dtype=int) for p in PARTS}
    for j, stage in enumerate(d.STAGES):
        name = group + "_" + stage
        if run.check(folder, name) != source[name]:
            raise ValueError("Unverified stage responses")
        for trial, row in run.records(folder, name):
            p, i, _, _, _, stop, s = row
            if text[p][i, j] is not None:
                raise ValueError("Duplicate response")
            text[p][i, j] = s
            cats[p][i, j] = measure.categories(s, stop == "stop", trial.order)
    for p in PARTS:
        if any(x is None for x in text[p].flat):
            raise ValueError("Missing stage observation")
        yield (
            p,
            text[p].reshape(24, -1, 2, 3).swapaxes(2, 3).reshape(24, -1, 6),
            cats[p].reshape(24, -1, 2, 3, 2).swapaxes(2, 3).reshape(24, -1, 6, 2),
        )


def items(root):
    from .extract import matrix

    left, right = np.triu_indices(6, 1)
    for group in GROUPS:
        for p, text, cats in raw(root / run.NAME, group):
            for i in range(24):
                samples = text[i]
                gram = np.broadcast_to(np.eye(6), (len(samples), 6, 6)).copy()
                vals = np.stack([matrix(row)[:15] for row in samples]) / d.SCALE
                gram[:, left, right] = gram[:, right, left] = vals
                scores = [g.distances(gram).mean(0)]
                invalid = cats[i, :, :, 0] == 3
                for cat in (cats[i, :, :, 0], cats[i, :, :, 1], invalid):
                    scores.append(
                        g.distances((cat[:, :, None] == cat[:, None, :]).astype(float)).mean(0)
                    )
                yield (
                    group,
                    p,
                    i,
                    *(f"{v:.12f}" for v in np.concatenate(scores)),
                    *numbers(invalid.reshape(-1, 3, 2).mean((0, 2))),
                )


def export(root, out):
    out.mkdir(exist_ok=True, parents=True)
    if (out / INPUT).exists() or (out / META).exists():
        raise ValueError("Existing stage inputs")
    (out / INPUT).write_bytes(encode(HEADER, items(root)))
    (out / META).write_text(json.dumps(metadata(out), indent=2, sort_keys=True) + "\n")


def load(out):
    if metadata(out) != json.loads((out / META).read_text()):
        raise ValueError("Stage input changed")
    with (out / INPUT).open(newline="") as f:
        rows = csv.reader(f)
        if next(rows) != list(HEADER):
            raise ValueError("Unexpected stage columns")
        for group, p in product(GROUPS, PARTS):
            arr = np.empty((24, len(HEADER) - 3))
            for i in range(24):
                row = next(rows)
                if row[:3] != [group, p, str(i)]:
                    raise ValueError("Bad template order")
                arr[i] = np.array(row[3:], dtype=float)
            if (
                not np.isfinite(arr).all()
                or np.abs(arr[:, :-3]).max() > 2
                or arr[:, -3:].min() < 0
                or arr[:, -3:].max() > 1
            ):
                raise ValueError("Bad stage value")
            yield group, p, arr[:, :-3].reshape(24, 4, 3), arr[:, -3:].mean(0)
        if next(rows, None) is not None:
            raise ValueError("Unexpected stage rows")


def rows(out, timing):
    for group, p, dist, invalid in load(out):
        for j, v in enumerate(MEASURES):
            yield (
                *timing((p, group, "stages", v), 24, 4, 100 * resample(dist[:, j])),
                *numbers(invalid),
            )


def prompt_rows(out, timing):
    for version, z in ancillary.same_version(out):
        for indices in combinations(range(4), 3):
            for mid in indices:
                a, c = [i for i in indices if i != mid]
                y = 100 * g.distances(g.take(z, g.indexed((a, mid, c), 2)))
                for j, view in enumerate(d.VIEWS):
                    yield timing(
                        ("settings", version, f"{a}_{mid}_{c}", view), 96, 48, resample(y[:, j])
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    export(a.runs, a.out)
