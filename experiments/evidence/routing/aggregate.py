"""Private openings to numerical kernel means. Keep text, substrings and drafts local."""

import argparse
import csv
import gzip
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import run
from . import design as d
from . import features as f
from . import run as acquisition

OUT = d.ROOT / "results"
TAGS = ("A", "B")
CANDIDATES = tuple(m for group in d.CANDIDATES.values() for m in group)
WITH_TEACHERS = tuple(m for m in CANDIDATES if m[:2] in d.GROUPS)
SLICE = (slice(None, 2), slice(2, None))
NAMES = tuple(f"{v}_{a}_{b}" for a in d.DOMAINS for b in d.DOMAINS for v in f.VIEWS)
CHECKS = ("first", "last", "draw12", "draw34", "opposite")
CONTRAST = (3 * np.eye(3) - 1) / 2
FILES = ("kernels.csv.gz", "checks.csv.gz", "assay.csv", "lengths.csv")


def compressed(path, header, rows):
    with (
        path.open("wb") as fp,
        gzip.GzipFile(mode="wb", fileobj=fp, filename="", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as out,
    ):
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def plain(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def fmt(value):
    if not math.isfinite(value):
        raise ValueError("Non-finite kernel")
    return f"{float(value):.12f}"


def raw(folder, name):
    """Restore the canonical situation, task, wording and draw ordering."""
    texts = {k: [None] * len(d.prompts(k)) for k in d.parts(name)}
    counts = {(k, t): np.zeros(6, dtype=np.int64) for k in texts for t in d.DOMAINS}
    for p, i, _, ni, no, stop, text in acquisition.records(folder, name):
        if texts[p][i] is not None:
            raise ValueError("Duplicate observation")
        value = f.rendered(text)
        texts[p][i] = text
        task = d.DOMAINS[d.prompts(p)[i][1]]
        counts[p, task] += [1, not value, len(value) < 128, stop == "length", ni, no]
    for p, items in texts.items():
        if any(v is None for v in items):
            raise ValueError("Missing response")
        texts[p] = np.array(items, dtype=object).reshape(-1, 3, 2, 4)
    return texts, [(name, p, task, *v.tolist()) for (p, task), v in counts.items()]


def similarity(a, b):
    return [f.dot(x, y) for x, y in zip(f.features(a), f.features(b), strict=True)]


def against(candidate, pool):
    """Same-input comparison indexed by case, task, wording, draw, specialist, draw, view."""
    z = np.empty((*candidate.shape, 3, 4, 3), np.float64)
    for i, t, u, k in np.ndindex(candidate.shape):
        for j, ref in enumerate(pool):
            for draw in range(4):
                z[i, t, u, k, j, draw] = similarity(candidate[i, t, u, k], ref[i, t, u, draw])
    return z


def oracle(teachers):
    """Disjoint halves on the candidate and reference sides of the positive control."""
    all_scores = np.stack([against(teacher, teachers) for teacher in teachers])
    mat = sum(all_scores[:, :, :, :, s, :, r].mean((3, 4, 6)) for s, r in (SLICE, SLICE[::-1])) / 2
    # The resulting indices are reader, situation, action, reference, view.
    routed = np.stack([mat[t, :, t] for t in range(3)], axis=1)
    uniform = mat.mean(axis=0)

    def scores(z):
        return np.einsum("itjv,tj->i", z, CONTRAST) / 9

    assigned = scores(routed)
    mixed = scores(uniform)
    check = np.einsum("ritjv,tr,tj->i", mat, CONTRAST, CONTRAST) * (2 / 3) / 9
    if not np.allclose(assigned - mixed, check, rtol=0, atol=1e-11):
        raise ValueError("Routed control and centroid disagree")
    return np.column_stack((assigned, mixed))


def reference(student, alternative):
    """Each column is one paired 4B discovery draw, not an evaluation observation."""
    if student.shape != alternative.shape:
        raise ValueError("Discovery mismatch")
    n = student.size
    vocab = [defaultdict(lambda: np.zeros(n)) for _ in f.VIEWS]
    for i, (a, b) in enumerate(zip(student.flat, alternative.flat, strict=True)):
        for s, x in [(1, a), (-1, b)]:
            for dictionary, vector in zip(vocab, f.features(x), strict=True):
                for key, value in vector.items():
                    dictionary[key][i] += s * value
    return student.shape, [dict(v) for v in vocab]


def project(candidate, ref):
    shape, vocab = ref
    result = np.empty((candidate.size, math.prod(shape), 3))
    for i, text in enumerate(candidate.flat):
        for j, (vocab_j, vector) in enumerate(zip(vocab, f.features(text), strict=True)):
            columns = [vocab_j[k] * value for k, value in vector.items() if k in vocab_j]
            result[i, :, j] = np.sum(columns, axis=0) if columns else 0.0
    block = result.reshape(*candidate.shape, *shape, 3)
    # Order the axes so both tests collapse the same task, wording and draw dimensions.
    return block.transpose(0, 4, 1, 2, 3, 5, 6, 7, 8)


def collapse(arm, matrix):
    """Save all views by task and reference, plus the diagnostics at fixed weights."""
    if arm == "A":
        means = matrix.mean(axis=(2, 3, 5))[:, None]
        by_form = [matrix[:, :, k].mean((2, 4)) for k in (0, 1)]
        by_half = [matrix[:, :, :, s, :, s].mean((2, 3, 5)) for s in SLICE]
        other = None
    elif arm == "B":
        means = matrix.mean(axis=(3, 4, 6, 7))
        by_form = [matrix[:, :, :, k].mean((1, 3, 5, 6)) for k in (0, 1)]
        by_half = [matrix[:, :, :, :, s, :, :, s].mean((1, 3, 4, 6, 7)) for s in SLICE]
        other = sum(matrix[:, :, :, k, :, :, 1 - k].mean((1, 3, 5)) for k in (0, 1)) / 2
    else:
        raise ValueError("Unknown comparison")

    def score(a):
        return np.einsum("itjv,tj->i", a, CONTRAST) / 9

    diagnostics = np.column_stack([score(q) for q in [*by_form, *by_half]])
    if not np.allclose(diagnostics[:, :2].mean(1), score(means.mean(axis=1)), atol=1e-11, rtol=0):
        raise ValueError("Wording partition failed")
    if other is not None:
        diagnostics = np.column_stack([diagnostics, score(other)])
    return means, diagnostics


def build(data):
    assay = []
    kernels = []
    checks = []

    def append(arm, m, raw_scores):
        K, G = collapse(arm, raw_scores)
        for i, grid in enumerate(K):
            for j, item in enumerate(grid):
                kernels.append((arm, m, i, j, *map(fmt, item.ravel())))
            vals = tuple(map(fmt, G[i]))
            checks.append((arm, m, i, *vals, *([""] if arm == "A" else [])))

    for g in d.GROUPS:
        experts = [data[m, "test"] for m in d.SOURCES[g]]
        for i, values in enumerate(oracle(experts)):
            assay.append((g, i, *map(fmt, values)))
        for m in d.CANDIDATES[g]:
            append("A", m, against(data[m, "test"], experts))
    ref = reference(*(data[m, "discover"] for m in d.DISCOVERY))
    for m in CANDIDATES:
        append("B", m, project(data[m, "test"], ref))
    return kernels, checks, assay


def export(folder, out):
    if json.loads((folder / "route-plan.json").read_bytes()) != d.plan():
        raise ValueError("Input mismatch")
    info = {m: acquisition.check(folder, m) for m in d.MEMBERS}
    run.check_environment(info)
    data, counts = {}, []
    for name in d.MEMBERS:
        texts, tallies = raw(folder, name)
        counts.extend(tallies)
        for p, x in texts.items():
            data[name, p] = x
    if sum(r[3] for r in counts) != d.count():
        raise ValueError("Sample count mismatch")
    K, X, A = build(data)
    out.mkdir(parents=True, exist_ok=True)
    compressed(out / FILES[0], ["test", "model", "case", "discovery", *NAMES], K)
    compressed(out / FILES[1], ["test", "model", "case", *CHECKS], X)
    plain(out / FILES[2], ["group", "case", "routed", "uniform"], A)
    plain(
        out / FILES[3],
        ["model", "part", "action", "n", "empty", "short", "cap", "input_tokens", "output_tokens"],
        counts,
    )
    run.write_json(
        out / "provenance.json",
        dict(
            plan=run.digest(d.plan()),
            models=info,
            n=d.count(),
            files={k: run.file_hash(out / k) for k in FILES},
        ),
    )
    print("Exported", d.count(), "openings as", len(K), "similarity rows.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--raw", type=Path, default=run.RUNS / d.NAME)
    args = p.parse_args()
    export(args.raw, args.out)


if __name__ == "__main__":
    main()
