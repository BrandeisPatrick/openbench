"""Optional offline reduction of existing, hash-checked private model replies."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.alignment import extract as previous
from experiments.confirm import design as confirm
from experiments.confirm import run as replicate
from experiments.evidence.routing import aggregate as old
from experiments.evidence.routing import design as early
from experiments.evidence.routing import features as f
from experiments.evidence.routing import run as routing
from experiments.replication import aggregate, run
from experiments.replication import design as bank
from experiments.shift import batch, release
from experiments.shift import design as shift

from . import data as d


def matrix(texts):
    """Kernel at the specified precision, upper triangle in row order."""
    original = [f.features(s) for s in texts]
    clean = [
        previous.masked(s) if previous.HEADING.match(f.rendered(s)) else u
        for s, u in zip(texts, original, strict=True)
    ]
    f.features.cache_clear()

    def pair(x, y):
        return round(d.SCALE * sum(f.dot(a, b) for a, b in zip(x, y, strict=True)) / 3)

    raw, diff = [], []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a = pair(original[i], original[j])
            b = (
                a
                if original[i] is clean[i] and original[j] is clean[j]
                else pair(clean[i], clean[j])
            )
            raw.append(a)
            diff.append(b - a)
    return raw + diff


def rows(panel, texts):
    if texts.shape != (panel.n, 3, 2, len(panel.models), panel.draws):
        raise ValueError("Different panel shape")
    for i, t, w in np.ndindex(panel.n, 3, 2):
        yield [i, d.TASKS[t], w, *matrix(texts[i, t, w].ravel())]


def qwen(root, size):
    folder = root / bank.NAME
    meta = json.loads((aggregate.OUT / aggregate.META).read_text())["members"]
    records = []
    for role in d.OPEN:
        key = size + "_" + role
        if run.check(folder, key) != meta[key]:
            raise ValueError("Different Qwen archive")
        records.append(aggregate.raw_records(folder, key)[0])
    if bank.prompts("repeat") != early.prompts("test"):
        raise ValueError("Unexpected problem bank")
    positions = np.asarray([row[:2] for row in shift.layout()])
    n = len(positions)
    for i, w in np.ndindex(n, 2):
        for t in range(3):
            if bank.prompts("new")[((i * 3 + t) * 4 + positions[i, w]) * 4][-1] != shift.prompt(
                i, t, w
            ):
                raise ValueError("Prompt alignment failed")
    arr = np.stack([r["new"] for r in records], axis=-2)
    for flip in (0, 1):
        yield arr[
            np.arange(n)[:, None, None], np.arange(3)[None, :, None], positions[:, None, :] ^ flip
        ]
    yield np.stack([r["repeat"] for r in records], axis=-2)


def stages(root, panel):
    folder = root / early.NAME
    expected = json.loads((old.OUT / "provenance.json").read_text())["models"]
    data = []
    for suffix in panel.models:
        name = panel.group + "_" + suffix
        if routing.check(folder, name)["sha256"] != expected[name]["sha256"]:
            raise ValueError("Different earlier archive")
        data.append(old.raw(folder, name)[0]["test"])
    return np.stack(data, axis=-2)


def initial(root):
    folder = root / "shift-v1"
    meta = json.loads((shift.OUT / "opus_inputs.json").read_text())
    if any(meta[k] != v for k, v in release.provenance(shift.OUT).items()):
        raise ValueError("Changed initial design")
    answers = {}
    for phase in batch.PHASES:
        if d.digest(batch.path(folder, phase, "answers")) != meta["acquisition"][phase]["sha256"]:
            raise ValueError("Different initial Opus archive")
        group = batch.read(folder, phase)
        if batch.quality(group, phase)["errors"] or answers.keys() & group.keys():
            raise ValueError("Incomplete Opus rows")
        answers.update(group)
    return np.stack(
        [np.stack([release.extract(answers, i, v) for v in d.VERSIONS], axis=-2) for i in range(96)]
    )


def matched(root):
    meta = json.loads((confirm.OUT / "inputs.json").read_text())
    if meta["order"] != confirm.manifest():
        raise ValueError("Changed matched design")
    data = np.full((2, 96, 3, 2, 4, 2), None, dtype=object)
    for part in range(4):
        answers, receipt = replicate.load(part, root / "confirm-v1")
        if receipt != meta["acquisition"][part]:
            raise ValueError("Different matched Opus archive")
        for v, i, t, w, b, s in confirm.cells(part):
            text = answers[confirm.key((v, i, t, w, b, s))]["text"]
            for flip in (0, 1) if t != 1 else (s,):
                data[flip, i, t, w, confirm.VERSIONS.index(v), b] = text
    if any(s is None for s in data.flat):
        raise ValueError("Missing reply")
    return data


def export(root, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)

    def write(panel, texts):
        old.compressed(out / panel.file, d.header(panel.width), rows(panel, texts))
        print("Reduced", panel.file, texts.size, flush=True)

    for j, size in enumerate(d.SIZES):
        for panel, data in zip(d.QWEN[j * 3 : j * 3 + 3], qwen(root, size), strict=True):
            write(panel, data)
    for panel in d.PRIOR:
        write(panel, stages(root, panel))
    write(d.OPUS[0], initial(root))
    for panel, data in zip(d.OPUS[1:], matched(root), strict=True):
        write(panel, data)
    (out / "inputs.json").write_text(json.dumps(d.manifest(out), indent=2, sort_keys=True) + "\n")
    d.verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    export(a.runs, a.out)
