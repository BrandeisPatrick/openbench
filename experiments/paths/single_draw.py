"""External, one-reply code prompts. No provider calls are made."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.alignment.data import encode
from experiments.delivery import design as q

from . import classification as clf
from . import cohort
from . import data as d
from . import geometry as g
from .statistics import number, numbers

PIN = "ee5b5bc806ffa96d2a5e441b7cfdd799d5fb8e26"
FILE = "code_predictions.csv"
META = "code_inputs.json"
SEED = 24122074
TRIALS = 200_000
HEADER = (
    "cap",
    "order",
    "case",
    "wording",
    "release",
    "s47",
    "s48",
    "s5",
    "s55",
    "mean",
    "sum",
    "unit",
    "adaptive",
)
RESULT = "cap order replies hits accuracy sign evidence threshold80 threshold360 exception360"
TERMS = "effect cap order first second value low high"


def metadata(folder):
    return {
        "protocol": PIN,
        "plan_sha256": d.digest(d.ROOT / "single_draw.md"),
        "original_plan": d.digest(q.ROOT / "design.py"),
        "archive": d.digest(q.OUT / "heldout_inputs.json"),
        "training_data": d.digest(folder / "inputs.json"),
        "predictions": d.digest(folder / FILE),
        "scale": 100_000_000,
    }


def ids():
    for h, (cap, order) in enumerate(q.CONDITIONS):
        for i, w, j in np.ndindex(48, 2, 4):
            yield (h, i, w, j), (cap, order, i, w, q.VERSIONS[j])


def held(root):
    from experiments.delivery import run

    from . import fit

    archive, meta = run.load(root / "delivery-v1")
    if meta != json.loads((q.OUT / "heldout_inputs.json").read_text())["raw"]:
        raise ValueError("Different coding archive")
    train, _ = fit.panels(root)
    replies = np.full((4, 48, 2, 4), None, dtype=object)
    for idx, (cap, order, i, w, name) in ids():
        replies[idx] = archive[q.key((name, i, w, cap, order))]["text"]
    estimates = np.zeros((*replies.shape, 8))
    for w in range(2):
        coeff = [fit.fit(train[key][:, 1, w]) for key in ("initial", *d.SIZES)]
        scores = fit.predict(coeff, replies[:, :, w])
        estimates[:, :, w, :, :4] = scores[..., 0, :]
        estimates[:, :, w, :, 4:] = scores[..., 1:, :].mean(-2)
    return np.rint(estimates * 10**8).astype(np.int64)


def export(root, folder):
    d.verify(folder)
    estimates = held(root)
    with (folder / FILE).open("xb") as f:
        f.write(encode(HEADER, ((*info, *estimates[key]) for key, info in ids())))
    with (folder / META).open("x") as f:
        f.write(json.dumps(metadata(folder), indent=2, sort_keys=True) + "\n")


def read(folder=d.OUT):
    if metadata(folder) != json.loads((folder / META).read_text()):
        raise ValueError("Changed external inputs")
    z = np.empty((4, 48, 2, 4, 8), dtype=np.int64)
    with (folder / FILE).open() as f:
        rows = csv.reader(f)
        if next(rows) != list(HEADER):
            raise ValueError("Coding columns")
        for key, info in ids():
            rec = next(rows)
            if len(rec) != len(HEADER) or rec[:5] != list(map(str, info)):
                raise ValueError("Coding response index")
            z[key] = rec[5:]
        if next(rows, None) is not None:
            raise ValueError("Extra coding scores")
    return z


def signs(values):
    contrast = (values[..., :3] - values[..., [3]]) / 1e8
    matrix = np.concatenate((contrast, np.ones_like(contrast[..., :1])), axis=-1)
    z = g.canonical_det(matrix)
    return np.where(np.abs(z) > 1e-10, np.sign(z), 0)


def service(values):
    for (cap, order), data in zip(q.CONDITIONS, values, strict=True):
        score = signs(data).mean(1)
        hits = np.trace(clf.vote(data).sum((0, 1)))
        low = g.lower_limit(score, 360)
        yield (
            cap,
            order,
            384,
            number(hits),
            number(hits / 384),
            number(score.mean()),
            f"{g.evalue(score):.10e}",
            *numbers([g.lower_limit(score, 80), low, low / 4]),
        )


def contrasts(y):
    # Scores are in the same units as the four-release checks in choices.csv.
    cells = (y[..., 2:].sum(-1) - y[..., :2].sum(-1)).mean(2) / 1e8
    for j, version in enumerate(q.VERSIONS):
        for group, (cap, order) in enumerate(q.CONDITIONS):
            x = cells[group, :, j]
            yield ("level", cap, order, version, ""), x
            if j > 0:
                yield (
                    ("release", cap, order, q.VERSIONS[j - 1], version),
                    x - cells[group, :, j - 1],
                )
            if order == "first":
                yield (
                    ("prompt", cap, "", version, ""),
                    x - cells[q.CONDITIONS.index((cap, "standard")), :, j],
                )
            if cap == 1536:
                yield (
                    ("cap", "", order, version, ""),
                    x - cells[q.CONDITIONS.index((512, order)), :, j],
                )


def effects(x):
    keys, data = zip(*contrasts(x), strict=True)
    if len(keys) != 44 or len(set(keys)) != 44:
        raise ValueError("Contrast count")
    z = np.column_stack(data)
    lo, hi = cohort.precise(z, SEED, TRIALS, 44)
    for i, k in enumerate(keys):
        yield (*k, *numbers([z[:, i].mean(), lo[i], hi[i]]))


def tables(folder=d.OUT):
    z = read(folder)
    return {
        "code_transfer.csv": encode(RESULT.split(), service(z[..., :4])),
        "code_sensitivity.csv": encode(TERMS.split(), effects(z[..., 4:])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.folder)
