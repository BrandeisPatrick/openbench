"""Apply the classifiers trained on Repeat without seeing any target template."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evidence import run
from experiments.evidence.routing.aggregate import compressed

from . import alternate as a
from . import data as d
from . import extract, stages

PIN = "0606a0e201d3f5b42488043884632b129e334285"
SCORES = "stage_transfer.csv.gz"
LENGTHS = "character_lengths.csv.gz"
META = "stage_transfer_inputs.json"
HEADER = ("group", "engine", "format", "template", "label", "calls", "hits12", "s0", "s1", "s2")
LEN = ("group", "case", "label", "characters")
ENGINES = ("ridge", "full")


def lengths(inputs):
    for group, values in inputs.items():
        for i, j in np.ndindex(48, 3):
            yield group, i, j, sum(len(s) for s in values[i, :, :, j].flat)


def score(estimators, text):
    # Compress exact repeats for speed. Restore the original multiplicities before scoring.
    docs, idx = np.unique(text.ravel(), return_inverse=True)
    z = np.zeros((len(docs), 3))
    for j in range(0, len(docs), 256):
        x = docs[j : j + 256]
        z[j : j + len(x)] = np.mean([fn(x) for fn in estimators], axis=0)
    values = np.rint(z[idx] * 10**8).astype(np.int64).reshape(24, -1, 3, 2, 3)
    votes = values == values.max(axis=-1, keepdims=True)
    v = votes * (12 // votes.sum(-1, keepdims=True))
    counts = np.diagonal(v.sum((1, 3)), axis1=-2, axis2=-1)
    score = values.sum((1, 3))
    for i, j in np.ndindex(24, 3):
        yield i, j, values.shape[1] * 2, counts[i, j], *score[i, j]


def rows(root, inputs):
    for group, other in (("tu", "ol"), ("ol", "tu")):
        target = {part: text for part, text, _ in stages.raw(root / run.NAME, group)}
        for engine in ENGINES:
            print("Stage transfer to", group, engine, flush=True)
            models = [a.classifier(inputs[other][:, t, w], engine) for t, w in np.ndindex(3, 2)]
            for part, text in target.items():
                for row in score(models, text):
                    yield group, engine, part, *row


def metadata(out):
    return {
        "plan": PIN,
        "protocol_sha256": d.digest(d.ROOT / "stage_check.md"),
        "inputs": {k: d.digest(out / k) for k in [LENGTHS, SCORES, a.META, stages.META]},
        "scale": 100_000_000,
        "fractional_hit_units": 12,
    }


def export(root, out):
    d.verify(out)
    if any((out / f).exists() for f in (SCORES, LENGTHS, META)):
        raise ValueError("Existing inputs")
    inputs = {panel.group: extract.stages(root, panel) for panel in d.PRIOR}
    compressed(out / LENGTHS, LEN, lengths(inputs))
    compressed(out / SCORES, HEADER, rows(root, inputs))
    (out / META).write_text(json.dumps(metadata(out), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.folder)
