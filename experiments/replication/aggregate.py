"""Keep openings local. Export semantic-free similarities per scenario and instruction."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.evidence.routing import features as f

from . import design as d
from . import run
from .design import core

OUT = d.ROOT / "results"
DATA = "similarities.csv.gz"
ASSAY = "teacher_check.csv"
COUNTS = "counts.csv"
META = "provenance.json"
FILES = (DATA, ASSAY, COUNTS)
CANDIDATES = (*d.STUDENTS, *d.BASELINES)
HEADER = [
    "panel",
    "model",
    "case",
    "form",
    "task",
    *(f"{s}_{role}_{v}" for s in d.SIZES for role in d.TEACHERS for v in f.VIEWS),
    "self",
    "first_half",
    "second_half",
]
FIELDS = (
    "panel",
    "model",
    "task",
    "n",
    "empty",
    "short",
    "capped",
    "input_tokens",
    "output_tokens",
)
TEST = ("panel", "size", "case", "form", "task", "routed", "uniform")
HALVES = (slice(0, 2), slice(2, 4))


def combine(x):
    out = defaultdict(float)
    for vec in x:
        for k, w in vec.items():
            out[k] += w / len(x)
    return dict(out)


def means(text):
    feats = [f.features(t) for t in text]
    if len(feats) != 4:
        raise ValueError("Expected four draws")
    return tuple(
        [combine([q[v] for q in feats[sl]]) for v in range(3)] for sl in (slice(None), *HALVES)
    )


def within(text):
    feats = [f.features(t) for t in text]
    return sum(f.dot(a[i], b[i]) for a, b in combinations(feats, 2) for i in range(3)) / 18


def kernel(a, b):
    return tuple(f.dot(u, v) for u, v in zip(a, b, strict=True))


def relative(values, task):
    return float(1.5 * (values[task] - values.mean()))


def assay(teachers, task):
    """Disjoint halves on both sides. Equal teacher averaging does not require zero score."""
    K = np.array([[np.mean(kernel(a[1], b[2])) for b in teachers] for a in teachers])
    mat = (K + K.T) / 2
    routed = relative(mat[task], task)
    uniform = relative(mat.mean(axis=0), task)
    v = np.eye(3)[task] - 1 / 3
    if not np.isclose(routed - uniform, 1.5 * v @ K @ v, atol=1e-12, rtol=0):
        raise ValueError("Invalid teacher control")
    return routed, uniform


def similarity(text, rosters, size, task):
    query = means(text)
    comparisons = [
        v for ref in d.SIZES for other in rosters[ref] for v in kernel(query[0], other[0])
    ]
    blocks = []
    for j in (1, 2):
        s = np.array([np.mean(kernel(query[j], t[j])) for t in rosters[size]])
        blocks.append(relative(s, task))
    return [*comparisons, within(text), *blocks]


def raw_records(folder, m):
    texts = {p: np.full(len(d.prompts(p)), None, dtype=object) for p in d.PANELS}
    counts = {(p, t): np.zeros(6, dtype=np.int64) for p in d.PANELS for t in range(3)}
    for p, i, _, ni, no, end, response in run.records(folder, m):
        if texts[p][i] is not None:
            raise ValueError("Duplicate output")
        texts[p][i] = response
        t = d.prompts(p)[i][1]
        normalized = f.rendered(response)
        counts[p, t] += [
            1,
            int(not normalized),
            int(len(normalized) < 128),
            int(end == "length"),
            ni,
            no,
        ]
    if any(any(s is None for s in seq) for seq in texts.values()):
        raise ValueError("Incomplete array")
    values = {p: x.reshape(d.N[p], 3, d.FORMS[p], d.DRAWS) for p, x in texts.items()}
    return values, [(p, m, d.TEACHERS[t], *v.tolist()) for (p, t), v in counts.items()]


def fmt(arr):
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite summary")
    return [f"{v:.12f}" for v in arr]


def generate(values, out, test):
    for p in d.PANELS:
        for i in range(d.N[p]):
            for form, t in np.ndindex(d.FORMS[p], 3):

                def get(m, p=p, i=i, t=t, form=form):
                    return values[m][p][i, t, form]

                roster = {g: [means(get(g + "_" + k)) for k in d.TEACHERS] for g in d.SIZES}
                for g in d.SIZES:
                    test.writerow((p, g, i, form, d.TEACHERS[t], *fmt(assay(roster[g], t))))
                    for role in CANDIDATES:
                        m = g + "_" + role
                        out.writerow(
                            (p, m, i, form, d.TEACHERS[t], *fmt(similarity(get(m), roster, g, t)))
                        )
            f.features.cache_clear()
            if (i + 1) % 24 == 0:
                print("Aggregated", p, i + 1, "situations", flush=True)


def export(folder, root):
    if json.loads((folder / run.PLAN).read_text()) != d.plan():
        raise ValueError("Wrong run")
    metadata = {m: run.check(folder, m) for m in d.MEMBERS}
    run.consistent(metadata)
    inputs = {}
    counts = []
    for m in d.MEMBERS:
        inputs[m], status = raw_records(folder, m)
        counts.extend(status)
    if sum(row[3] for row in counts) != d.count():
        raise ValueError("Incorrect acquisition total")
    root.mkdir(parents=True, exist_ok=True)
    with (root / COUNTS).open("w", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(counts)
    with (
        (root / DATA).open("wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream,
        (root / ASSAY).open("w", newline="") as teacher,
    ):
        main = csv.writer(stream, lineterminator="\n")
        check = csv.writer(teacher, lineterminator="\n")
        main.writerow(HEADER)
        check.writerow(TEST)
        generate(inputs, main, check)
    core.write_json(
        root / META,
        dict(
            plan=core.digest(d.plan()),
            n=d.count(),
            members=metadata,
            files={n: core.file_hash(root / n) for n in FILES},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=run.RAW)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    export(args.raw, args.root)
