"""Explore the observed rewrite pattern without using the targets' own teachers."""

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from .. import run
from . import actions, analyze, design
from . import aggregate as ag
from . import routing_stats as stats
from . import run as acquisition

DATA = "proxy_scores.csv.gz"
META = "proxy_inputs.json"
OUTPUT = "proxies.csv"
ROSTER = {
    "q4": {"sm": 1.0},
    "q8": {"sm": 1.0},
    "sm": {"q4": 0.5, "q8": 0.5},
    **{g: {"sm": 0.5, "q4": 0.25, "q8": 0.25} for g in ("q9", "tu", "ol")},
}
HEADER = ["reference", *actions.HEADER]
METRICS = (
    "solve",
    "program",
    "rewrite",
    "mean",
    "solve_interaction",
    "program_interaction",
    "rewrite_interaction",
)


def inputs(folder):
    return {
        "reference_weights": ROSTER,
        **{file: run.file_hash(folder / file) for file in (DATA, "provenance.json")},
    }


def cross_groups():
    return [(m, g) for m in ag.CANDIDATES for g in ROSTER[m[:2]]]


def export(raw, folder):
    analyze.verify(folder)
    record = json.loads((folder / "provenance.json").read_text())["models"]

    def opening(name):
        if acquisition.check(raw, name) != record[name]:
            raise ValueError("Source mismatch")
        return ag.raw(raw, name)[0]["test"]

    def lines():
        for source in design.GROUPS:
            teachers = [opening(m) for m in design.SOURCES[source]]
            for model, ref in cross_groups():
                if source != ref:
                    continue
                matrix = ag.against(opening(model), teachers)
                values = actions.center(matrix.mean(axis=(3, 5, 6))).transpose(0, 2, 1, 3)
                for i, w in np.ndindex(48, 2):
                    yield [source, model, i, w, *map(ag.fmt, values[i, w].ravel())]
            ag.f.features.cache_clear()

    ag.compressed(folder / DATA, HEADER, lines())
    run.write_json(folder / META, inputs(folder))


def merge(source):
    if set(source) != set(cross_groups()):
        raise ValueError("Unexpected candidates or specialists")
    out = {}
    for m in ag.CANDIDATES:
        refs = ROSTER[m[:2]]
        out[m] = sum(w * source[m, s] for s, w in refs.items())
    return out


def load(folder):
    analyze.verify(folder)
    if json.loads((folder / META).read_text()) != inputs(folder):
        raise ValueError("Changed inputs")
    matrices = {p: np.full((48, 2, 3, 3), np.nan) for p in cross_groups()}
    with gzip.open(folder / DATA, "rt", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != HEADER:
            raise ValueError("Bad proxy columns")
        for ref, m, idx, wording, *cells in reader:
            i, w = int(idx), int(wording)
            if not (0 <= i < 48 and w in (0, 1) and len(cells) == 9):
                raise ValueError("Unknown scenario, wording or entry")
            x = matrices[m, ref][i, w]
            if not np.isnan(x).all():
                raise ValueError("Duplicate row")
            x[:] = np.array(cells, dtype=float).reshape(3, 3)
            if not np.all(abs(x) <= 1) or not np.allclose(x.sum(axis=1), 0, rtol=0, atol=2e-12):
                raise ValueError("Bad specialist difference")
    if not all(np.isfinite(q).all() for q in matrices.values()):
        raise ValueError("Incomplete proxy experiment")
    return merge(matrices)


def values(matrix):
    by_task = actions.contrasts(matrix)
    return np.concatenate(
        [by_task[..., 0], by_task[..., 0].mean(-1, keepdims=True), by_task[..., 1]], axis=-1
    )


def results(data):
    rows, selected, draws = [], [], []
    for a, b, category in stats.SPECS["B"]:
        effects = values(data[a] - data[b])
        for j, metric in enumerate(METRICS):
            impact = effects[:, :, j]
            x = impact.mean(1, keepdims=True)
            first, last = impact.mean(0)
            r = stats.summary(x)
            record = dict(
                left=a,
                right=b,
                role=category,
                metric=metric,
                **r,
                first=first,
                last=last,
                band_low="",
                band_high="",
                positive="",
            )
            if metric == "rewrite":
                record["positive"] = min(first, last, r["low"]) > stats.EPS / 100
                selected.append(record)
                draws.append(stats.bootstrap(x))
            rows.append(record)
    if len(selected) != 22:
        raise ValueError("Incomplete comparison set")
    widths = actions.bands(np.array([item["mean"] for item in selected]), np.column_stack(draws))
    for record, h in zip(selected, widths, strict=True):
        record.update(band_low=record["mean"] - h, band_high=record["mean"] + h)
    return [stats.to_points(item) for item in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--export", action="store_true")
    flags.add_argument("--write", action="store_true")
    p.add_argument("--root", type=Path, default=ag.OUT)
    p.add_argument("--raw", type=Path, default=run.RUNS / design.NAME)
    args = p.parse_args()
    if args.export:
        export(args.raw, args.root)
        return
    rows = results(load(args.root))
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / OUTPUT
        ag.plain(file, list(rows[0]), [r.values() for r in rows])
        target = args.root / OUTPUT
        if args.write:
            target.write_bytes(file.read_bytes())
        elif target.read_bytes() != file.read_bytes():
            raise ValueError("Stale proxy analysis")
    print("Verified", len(rows), "cross-project comparisons.")


if __name__ == "__main__":
    main()
