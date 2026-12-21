"""Private responses to text-free sufficient statistics for the public analysis."""

import csv
import gzip
import io
import json
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

from . import measure, models, probes, rule, run
from .cases import DOMAINS, ROOT

DEST = ROOT / "results"
FAMILIES = {
    "learn": tuple(name for group in DOMAINS.values() for name in group[:3]),
    "test": tuple(name for group in DOMAINS.values() for name in group[3:]),
}
FAMILIES["work"] = FAMILIES["test"]
CHOICES = ("low", "high", "unknown", "invalid")
STAT = ("n", *CHOICES, *["other_" + k for k in CHOICES], "capped", "input_tokens", "output_tokens")
HEADER = ("model", "panel", "family", "form", "high", "missing", "cue", "position", "block", *STAT)
MATCHES = (
    "group",
    "panel",
    "family",
    "form",
    "decoder",
    "left",
    "right",
    "n",
    "aligned",
    "shifted",
)


@contextmanager
def csv_out(path, header):
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        yield writer


def read_model(folder, name):
    """Index by the canonical trial ID, never by generation/storage order."""
    arrays = {p: np.full((len(probes.tasks(p)), 5), -1, dtype=np.int32) for p in models.parts(name)}
    for trial, row in run.records(folder, name):
        part, idx, _, ntin, ntout, stop, answer = row
        exact, other = measure.categories(answer, stop == "stop", trial.order)
        arrays[part][idx] = [exact, other, int(stop == "length"), ntin, ntout]
    if any(np.any(x < 0) for x in arrays.values()):
        raise ValueError(f"Missing {name} data")
    return {k: v.reshape(*rule.shape(k), 5) for k, v in arrays.items()}


def reduce_cases(x, part):
    """Sufficient counts for linear scores. For work pool both blocks and all rotations."""
    axis = (1, 6, 7) if part == "work" else (1,)
    count = [np.ones(x.shape[:-1], dtype=np.int32)]
    count.extend((x[..., d] == k).astype(np.int32) for d in (0, 1) for k in range(4))
    count.extend(x[..., d] for d in (2, 3, 4))
    v = np.stack(count, axis=-1).sum(axis=axis, keepdims=True, dtype=np.int64)
    return v[:, 0]


def stats_rows(name, part, v):
    for idx in np.ndindex(v.shape[:-1]):
        f, t, high, missing, cue, pos, block = idx
        form = "work" if part == "work" else probes.ARMS[t]
        if part == "work":
            pos = block = "all"
        yield (name, part, FAMILIES[part][f], form, high, missing, cue, pos, block, *v[idx])


def agreements(vectors, part):
    """Each element counts comparisons of block 0 from i and block 1 from j."""
    members = tuple(vectors)
    shape = vectors[members[0]].shape
    n = shape[1] * shape[3] * shape[4] * shape[5] * shape[6]
    for j, decoder in enumerate(("exact", "relaxed")):
        for i in range(shape[2]):
            form = "work" if part == "work" else probes.ARMS[i]
            rightset = {m: x[:, :, i, ..., 1, j] for m, x in vectors.items()}
            for lhs, rhs in ((m, k) for m in members for k in members):
                left = vectors[lhs][:, :, i, ..., 0, j]
                right = rightset[rhs]
                aligned = (left == right).reshape(shape[0], -1).sum(axis=1)
                if part != "work":
                    rotated = np.roll(right, 4, axis=1)
                    shifted = (left == rotated).reshape(shape[0], -1).sum(axis=1)
                for ix, template in enumerate(FAMILIES[part]):
                    yield (
                        lhs[:2],
                        part,
                        template,
                        form,
                        decoder,
                        lhs,
                        rhs,
                        n,
                        int(aligned[ix]),
                        "" if part == "work" else int(shifted[ix]),
                    )


def export(folder, dest):
    if json.loads((folder / "manifest.json").read_text()) != run.plan():
        raise ValueError("Mismatched acquisition")
    info = {m: run.check(folder, m) for m in models.ROSTER}
    run.check_environment(info)
    dest.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for m in models.ROSTER:
        groups[m[:2]].append(m)
    total = 0
    with (
        csv_out(dest / "counts.csv.gz", HEADER) as counts,
        csv_out(dest / "agreement.csv.gz", MATCHES) as paired,
    ):
        for key, names in groups.items():
            group = {}
            for name in names:
                a = read_model(folder, name)
                group[name] = a
                for part, v in a.items():
                    columns = reduce_cases(v, part)
                    counts.writerows(stats_rows(name, part, columns))
                    total += int(columns[..., 0].sum())
            if key in models.TEACHERS:
                for part in ("test", "work"):
                    paired.writerows(agreements({m: obj[part] for m, obj in group.items()}, part))
    if total != run.planned_count():
        raise ValueError("Bad response count")
    datasets = {n: run.file_hash(dest / n) for n in ("counts.csv.gz", "agreement.csv.gz")}
    run.write_json(
        dest / "provenance.json",
        dict(plan=run.digest(run.plan()), n=total, models=info, aggregates=datasets),
    )
    print(f"Exported {total:,} responses as counts and cross-block agreements.")


if __name__ == "__main__":
    export(run.RUNS / run.NAME, DEST)
