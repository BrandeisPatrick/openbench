"""Score the alternate classifiers and apply one conservative threshold across designs."""

import csv
import gzip
import json

import numpy as np

from experiments.alignment.data import encode

from . import alternate as a
from . import classification as classifier
from . import data as d
from . import geometry as g
from . import predictors as p
from .analysis import batch_scores, subset_scores
from .statistics import interval, number, numbers, resample

COLUMNS = (
    "study engine group source labels calls hits accuracy "
    "units correct assignment_credit predicted balanced"
)
EVIDENCE = (
    "design engine panel score n mean threshold lower except_two except_three batches batch_lower"
)
ACCURACY = "engine panel n hits calls rate low high e_two e_three"


def read(out):
    if a.metadata(out) != json.loads((out / a.META).read_text()):
        raise ValueError("Changed sensitivity inputs")
    with gzip.open(out / a.FILE, "rt", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != list(a.HEADER):
            raise ValueError("Incorrect prediction fields")
        for key in a.design():
            n, k, reps = (48, 3, 24) if key[0] in a.BENCHES else (96, 4, 12)
            hit = np.empty((n, k), dtype=np.int64)
            total = np.empty((n, k, k), dtype=np.int64)
            for i, j in np.ndindex(n, k):
                row = next(rows)
                if (
                    len(row) != len(a.HEADER)
                    or row[:6] != [*key, str(i), str(j)]
                    or (k == 3 and row[-1])
                ):
                    raise ValueError("Classifier labels")
                hit[i, j] = int(row[6])
                total[i, j] = row[7 : 7 + k]
            if hit.min() < 0 or hit.max() > 12 * reps:
                raise ValueError("Incorrect classifier counts")
            if key[1] != "ridge" and (
                total.min() < 0 or abs(total.sum(-1) - reps * 10**8).max() > k * reps / 2
            ):
                raise ValueError("Probabilities do not sum to one")
            yield key, hit / 12, reps, total
        if next(rows, None) is not None:
            raise ValueError("Unexpected classification rows")


def diagnostic(prefix, panel, score, observed, threshold):
    grouped = batch_scores(observed, panel)
    if score == "accuracy":
        low = classifier.accuracy_lower(observed, threshold)
        batch = classifier.accuracy_lower(grouped, threshold)
        e2, e3 = max(0, low - 0.5), max(0, low - 0.75)
    else:
        low = g.lower_limit(observed, threshold)
        batch = g.lower_limit(grouped, threshold)
        e2, e3 = (low / 3, np.nan) if score == "sign3" else (np.nan, low / 4)
    return (
        *prefix,
        panel,
        score,
        len(observed),
        number(observed.mean()),
        threshold,
        *numbers([low, e2, e3]),
        len(grouped),
        number(batch),
    )


def recheck(out):
    for panel in d.OPUS[:2]:
        z = d.read(panel, out)[:, :, :, 0, -8:, -8:]
        for k in (3, 4):
            estimates = subset_scores(z, k)[..., 0].mean((1, 2))
            yield diagnostic(("two", "kernel"), panel.name, f"sign{k}", estimates, 280)
    data = p.read(out)
    for t in p.RELEASE[:2]:
        z = data[t]
        acc = np.diagonal(classifier.vote(z).mean((1, 2, 4)), axis1=-1, axis2=-2).mean(-1)
        yield diagnostic(("single", "ridge"), t.panel, "accuracy", acc, 280)
        for k in (3, 4):
            s = classifier.orientations(z, k).mean((1, 2))
            yield diagnostic(("single", "ridge"), t.panel, f"sign{k}", s, 280)


def tables(out=d.OUT):
    rows = []
    direct = []
    bounds = list(recheck(out))
    for key, hit, reps, totals in read(out):
        k = hit.shape[1]
        total = totals.sum(0)
        prediction = classifier.vote(total)
        credit, label = classifier.assign(total)
        n = hit.size * reps
        score = hit.mean(1) / reps
        rows.append(
            (
                *key,
                k,
                n,
                *numbers([hit.sum(), score.mean()]),
                k,
                *numbers([np.trace(prediction), credit]),
                classifier.names(prediction),
                label,
            )
        )
        if key[0] == "external":
            table = interval(resample(score))
            direct.append(
                (
                    key[1],
                    key[2],
                    len(hit),
                    number(hit.sum()),
                    n,
                    *numbers(table),
                    *(f"{classifier.accuracy_e(score, b):.10e}" for b in (0.5, 0.75)),
                )
            )
            for cut in (80, 280):
                bounds.append(diagnostic(("single", key[1]), key[2], "accuracy", score, cut))
    if sum(v[6] == 280 for v in bounds) != 14:
        raise ValueError("Family size")
    return {
        "alternatives.csv": encode(COLUMNS.split(), rows),
        "lexical.csv": encode(ACCURACY.split(), direct),
        "thresholds.csv": encode(EVIDENCE.split(), bounds),
    }
