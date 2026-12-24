"""Check the frozen identification rule against refitting on the new coding instruction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.alignment.data import encode
from experiments.delivery import design as q

from . import alternate, cohort, extract
from . import classification as cl
from . import data as d
from . import single_draw as sd
from .statistics import number, numbers

PIN = "2c77b02fea8042ef808b4bed3659d25eae01887a"
FILE = "refitted_predictions.csv"
META = "refit_inputs.json"
COLUMNS = (
    "engine",
    "fitted",
    "cap",
    "order",
    "case",
    "wording",
    "release",
    "s47",
    "s48",
    "s5",
    "s55",
)
QUALITY = "engine fitted cap order hits calls rate fold0 fold1"
DIFF = "effect fixed mean low high"
CONFUSION = "cap order release called47 called48 called5 called55 changed_call changed_scores"


def metadata(folder):
    return {
        "plan": PIN,
        "followup": "cd96ff4f132a889c0ff5318116170d25512b799a",
        "followup_sha256": d.digest(d.ROOT / "measurement.md"),
        "protocol_sha256": d.digest(d.ROOT / "refit.md"),
        "sources": {name: d.digest(folder / name) for name in (sd.META, alternate.META, sd.FILE)},
        "score_sha256": d.digest(folder / FILE),
        "scale": 10**8,
    }


def split():
    return np.arange(48) % 12 // 6


def design():
    yield "full", "initial"
    yield "opening", "initial"
    for engine in ("ridge", "full", "opening"):
        for order in q.ORDERS:
            yield engine, order


def results(root):
    import sklearn

    from experiments.delivery import run

    if sklearn.__version__ != "1.7.2":
        raise ValueError("Different scikit-learn version")
    raw, meta = run.load(root / "delivery-v1")
    if meta != json.loads((q.OUT / "heldout_inputs.json").read_text())["raw"]:
        raise ValueError("Unrecognized coding archive")
    replies = np.full((4, 48, 2, 4), None, dtype=object)
    for idx, (cap, order, i, w, name) in sd.ids():
        replies[idx] = raw[q.key((name, i, w, cap, order))]["text"]
    initial = extract.initial(root)[:, 1, :, 2:]
    for engine, condition in design():
        pred = np.full((*replies.shape, 4), np.nan)
        for w in range(2):
            if condition == "initial":
                predict = alternate.classifier(initial[:, w], engine)
                pred[:, :, w] = predict(replies[:, :, w])
            else:
                for cap in q.CAPS:
                    for part in (0, 1):
                        test = split() == part
                        h = q.CONDITIONS.index((cap, condition))
                        predict = alternate.classifier(replies[h, ~test, w, :, None], engine)
                        for order in q.ORDERS:
                            k = q.CONDITIONS.index((cap, order))
                            pred[k, test, w] = predict(replies[k, test, w])
        if not np.isfinite(pred).all():
            raise ValueError("Unfilled predictions")
        rounded = np.rint(10**8 * pred).astype(np.int64)
        for idx, key in sd.ids():
            yield (engine, condition, *key, *rounded[idx])


def export(root, out):
    sd.read(out)
    buf = encode(COLUMNS, results(root))
    with (out / FILE).open("xb") as f:
        f.write(buf)
    with (out / META).open("x") as f:
        f.write(json.dumps(metadata(out), indent=2, sort_keys=True) + "\n")


def read(out):
    if metadata(out) != json.loads((out / META).read_text()):
        raise ValueError("Changed scoring inputs")
    with (out / FILE).open() as stream:
        rows = csv.reader(stream)
        if next(rows) != list(COLUMNS):
            raise ValueError("Refitted columns")
        for model in design():
            pred = np.empty((4, 48, 2, 4, 4), dtype=np.int64)
            for idx, info in sd.ids():
                row = next(rows)
                if tuple(row[:7]) != (*model, *map(str, info)) or len(row) != len(COLUMNS):
                    raise ValueError("Unmatched classifier rows")
                pred[idx] = row[7:]
            if model[0] != "ridge" and (abs(pred.sum(-1) - 1e8) > 2).any():
                raise ValueError("Invalid class probabilities")
            yield model, pred
        if next(rows, None) is not None:
            raise ValueError("Extra score row")


def rates(pred):
    return np.diagonal(cl.vote(pred), axis1=-2, axis2=-1).mean((2, 3))


def comparison(p):
    results = []
    for cap in q.CAPS:
        i, j = (q.CONDITIONS.index((cap, mode)) for mode in q.ORDERS)
        results.append(("first_minus_standard", cap, p[j] - p[i]))
    for mode in q.ORDERS:
        i, j = (q.CONDITIONS.index((cap, mode)) for cap in q.CAPS)
        results.append(("long_minus_short", mode, p[j] - p[i]))
    delta = np.array([x[-1] for x in results]).T
    lo, hi = cohort.precise(delta, sd.SEED, sd.TRIALS, len(results))
    for i, (name, key, values) in enumerate(results):
        yield (name, key, *numbers((values.mean(), lo[i], hi[i])))


def outcomes(model, pred):
    for (cap, order), vals in zip(q.CONDITIONS, rates(pred), strict=True):
        yield (
            *model,
            cap,
            order,
            number(vals.sum() * 8),
            384,
            number(vals.mean()),
            *numbers(vals[split() == j].mean() for j in (0, 1)),
        )


def confusion(pred):
    chosen = cl.vote(pred)
    for j, (cap, order) in enumerate(q.CONDITIONS):
        h = q.CONDITIONS.index((next(v for v in q.CAPS if v != cap), order))
        for v, name in enumerate(q.VERSIONS):

            def diff(x, v=v, j=j, h=h):
                return int((x[j, :, :, v] != x[h, :, :, v]).any(-1).sum())

            yield (
                cap,
                order,
                name,
                *numbers(chosen[j, :, :, v].sum((0, 1))),
                diff(chosen),
                diff(pred),
            )


def tables(out=d.OUT):
    initial = sd.read(out)[..., :4]
    scores = list(outcomes(("ridge", "initial"), initial))
    for model, vals in read(out):
        scores.extend(outcomes(model, vals))
    return {
        "refit.csv": encode(QUALITY.split(), scores),
        "accuracy_changes.csv": encode(DIFF.split(), comparison(rates(initial))),
        "code_confusion.csv": encode(CONFUSION.split(), confusion(initial)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.folder)
