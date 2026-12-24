"""Optional reduction from the two hash-checked private response archives.

The public calculation starts at results/ and never imports this module.
"""

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from experiments.evidence.routing import features as f
from experiments.replication import aggregate, run
from experiments.replication import design as bank
from experiments.shift import batch, calibrate, measure, release
from experiments.shift import design as d

from . import data as db

HEADING = re.compile(r"^#{1,6}\s+")
SOURCE = "e46664a77b2950ec56ba2b7ba261fa0162bbcf19"


def archives(root):
    inputs = json.loads((d.OUT / "opus_inputs.json").read_text())
    for k, v in release.provenance(d.OUT).items():
        if inputs[k] != v:
            raise ValueError("Different Opus schedule, code or summaries")
    opus = {}
    for phase in ("pilot", "rest"):
        directory = root / "shift-v1"
        if (
            db.digest(batch.path(directory, phase, "answers"))
            != inputs["acquisition"][phase]["sha256"]
        ):
            raise ValueError("Archived Opus responses changed")
        group = batch.read(directory, phase)
        if batch.quality(group, phase)["errors"] or opus.keys() & group.keys():
            raise ValueError("Invalid Opus batch")
        opus.update(group)
    directory = root / bank.NAME
    inputs = calibrate.read_inputs()["new_repeat"]
    qwen = {}
    for name in db.OPEN:
        if run.check(directory, name)["sha256"] != inputs[name]:
            raise ValueError("Archived open responses changed")
        qwen[name] = aggregate.raw_records(directory, name)[0]["new"]
    return qwen, opus


def responses(qwen, opus, i):
    for task, wording, draw in np.ndindex(3, 2, 4):
        form = d.layout()[i][wording]
        rec = bank.prompts("new")[((i * 3 + task) * 4 + form) * 4 + draw]
        if rec != (i, task, form, draw, d.prompt(i, task, wording)):
            raise ValueError("User prompt mismatch")
    a = np.stack([calibrate.select(qwen[k], "new", i) for k in db.OPEN])
    versions = d.MODELS if i in d.selected("48d") else d.VERSIONS
    b = np.stack([release.extract(opus, i, v) for v in versions])
    # First 15 arrays are draws 1 and 2. The next 15 hold draws 3 and 4.
    return np.concatenate([a[..., :2], a[..., 2:], b])


def masked(text):
    """Trim and normalize once, take 128 characters, delete the marker, never refill."""
    opening = HEADING.sub("", f.rendered(text), count=1)
    simple = re.sub(r"\s+", " ", re.sub(r"\d+", "#", opening.casefold()))
    return (
        {(n, simple[:n]): 0.5 for n in f.WIDTHS},
        f.trigrams(simple),
        f.trigrams(f.skeleton(opening)),
    )


def views(texts, convert):
    items = [convert(t) for t in texts.flat]
    f.features.cache_clear()
    for j in range(3):
        x = measure.dense([v[j] for v in items]).reshape(*texts.shape, -1).mean(axis=3)
        x -= x.mean(axis=1, keepdims=True)
        yield x


def deltas(x):
    def q(z):
        by_size = z.reshape(3, 5, 3, 2, -1)
        return np.stack([by_size[:, b] - by_size[:, a] for a, b in db.PAIRS])

    first, last = q(x[:15]), q(x[15:30])
    y = np.diff(x[30:36], axis=0)
    return (first + last) / 2, y, first, last


def cross(a, b):
    """Sum over the two wordings, leaving task and open size explicit."""
    return np.einsum("cmtwf,etwf->cemt", a, b[:, :, ::-1]) * (50 / 6)


def heldout(texts):
    """Evaluate all three change references without using the target size or any Opus text."""

    def per_view(x):
        changes = deltas(x)[0]
        null = x[15:30:5] - x[:15:5]
        targets = np.concatenate([changes, null[None]])
        references = (np.roll(changes, 1, axis=1) + np.roll(changes, -1, axis=1)) / 2
        score = np.einsum("istwf,jstwf->sij", targets, references[:, :, :, ::-1])
        t2 = np.einsum("istwf,istwf->si", targets, targets)
        r2 = np.einsum("jstwf,jstwf->sj", references, references)
        return np.stack(np.broadcast_arrays(score, t2[..., None], r2[:, None]), axis=-1) * (50 / 6)

    def average(convert):
        return np.mean([per_view(x) for x in views(texts[:30], convert)], axis=0)

    return np.concatenate([average(f.features), average(masked)[..., :1]], axis=-1)


def reduced(texts):
    values, checks = [], []
    for x in views(texts, f.features):
        a, b, left, right = deltas(x)
        direct = cross(a, b)

        def overall(y):
            return y.sum(axis=-1).mean(axis=-1)

        def across(first, second):
            return np.einsum("cmtwf,cmtwf->cm", first, second).mean(axis=1) * (50 / 6)

        a2 = across(a, a)
        b2 = np.einsum("etwf,etwf->e", b, b) * (50 / 6)
        parts = [
            direct.sum(-1),
            direct.mean(2),
            overall(direct)[..., None],
            overall(cross(a, b[:, :, ::-1]))[..., None],
            overall(cross(left, b))[..., None],
            overall(cross(right, b))[..., None],
            np.broadcast_to(a2[:, None, None], (3, 5, 1)),
            np.broadcast_to(b2[None, :, None], (3, 5, 1)),
        ]
        values.append(np.concatenate(parts, axis=-1))
        null = x[15:30:5] - x[:15:5]
        extra = overall(cross(a, (x[37] - x[36])[None]))[:, 0] if len(x) > 36 else np.zeros(3)
        checks.append(
            np.concatenate(
                [
                    across(a, np.roll(a, -1, axis=1)[:, :, :, ::-1]),
                    across(left, right[:, :, :, ::-1]),
                    overall(cross(null[None], b))[0],
                    extra,
                ]
            )
        )

    def alternative(func):
        products = [cross(*deltas(x)[:2]) for x in views(texts[:36], func)]
        return np.mean(products, axis=(0, 3)).sum(-1)

    short = alternative(lambda t: f.features(f.rendered(t)[:64]))
    stripped = alternative(masked)
    mean = np.mean(values, axis=0)
    components = np.stack([v[..., 6] for v in values], axis=-1)
    table = np.concatenate(
        [
            mean[..., :6],
            components,
            short[..., None],
            mean[..., 7:10],
            stripped[..., None],
            mean[..., 10:],
        ],
        axis=-1,
    )
    count = np.array(
        [sum(HEADING.match(f.rendered(t)) is not None for t in a[1].flat) for a in texts[:36]]
    )
    return table, np.mean(checks, axis=0), np.r_[count[:15] + count[15:30], count[30:]]


def other_questions(block):
    """Compute all pairings within a topic and placement cell by pooling sizes first."""
    vectors = []
    for texts in block:
        for k, t, w in np.ndindex(8, 3, 2):
            if k < 3:
                groups = [texts[np.arange(offset, 30, 5), t, w] for offset in db.PAIRS[k]]
            else:
                groups = [texts[30 + j, t, w] for j in (k - 3, k - 2)]
            row = [{} for _ in f.VIEWS]
            for sign, group in zip((-1, 1), groups, strict=True):
                for text in group.flat:
                    for v, arr in zip(f.features(text), row, strict=True):
                        for key, value in v.items():
                            arr[key] = arr.get(key, 0) + sign * value / group.size
            vectors.append(row)
        f.features.cache_clear()
    matrix = np.zeros((6, 6, 3, 5))
    for v in range(3):
        x = measure.dense([item[v] for item in vectors]).reshape(6, 8, 3, 2, -1)
        # Task centering is an orthogonal projection, so it is enough to apply it once.
        for t, w in np.ndindex(3, 2):
            a = x[:, :3, t, w] - x[:, :3, :, w].mean(2)
            b = x[:, 3:, t, 1 - w]
            prod = a.reshape(18, -1) @ b.reshape(30, -1).T
            matrix += prod.reshape(6, 3, 6, 5).transpose(0, 2, 1, 3) * (50 / 18)
    return matrix.transpose(0, 2, 3, 1)


def export(root, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh directory")
    inputs = archives(root)
    results = {}
    for block in db.groups():
        texts = [responses(*inputs, i) for i in block]
        for i, t, other in zip(block, texts, other_questions(texts), strict=True):
            scores, ctrl, head = reduced(t)
            results[i] = np.concatenate([scores, other], axis=-1), ctrl, head, heldout(t)
    cases, controls, counts, targets = [], [], [], []
    for i in range(96):
        scores, ctrl, head, pool = results[i]
        for s, k, j in np.ndindex(3, 4, 3):
            targets.append(
                (i, db.SIZES[s], db.TARGETS[k], db.TYPES[j], *aggregate.fmt(pool[s, k, j]))
            )
        for k, e in np.ndindex(3, 5):
            cases.append((i, db.TYPES[k], db.EDGES[e], *aggregate.fmt(scores[k, e])))
        controls.append((i, *aggregate.fmt(ctrl)))
        counts.append((i, *head))
    out.mkdir(parents=True, exist_ok=True)
    records = [
        db.encode(("case", "contrast", "edge", *db.FIELDS), cases),
        db.encode(("case", *db.CHECKS), controls),
        db.encode(("case", *db.MODELS), counts),
        db.encode((*db.HOLD_KEYS, *db.HOLD_FIELDS), targets),
    ]
    for name, content in zip(db.RECORDS, records, strict=True):
        if name.endswith(".gz"):
            stream = (out / name).open("wb")
            with stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as gz:
                gz.write(content)
        else:
            (out / name).write_bytes(content)
    meta = {
        "source_revision": SOURCE,
        "inputs": {k: db.digest(out / k) for k in db.RECORDS},
        "parents": {k: db.digest(db.ROOT.parent / k) for k in db.PARENTS},
    }
    (out / "inputs.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    db.heldout(out, db.load(out)[2])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.runs, args.output)
