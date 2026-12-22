"""Paired change in rewrite preference under alternative references."""

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from .. import run
from . import actions, analyze, design, proxies
from . import aggregate as ag
from . import routing_stats as stats
from . import run as acquisition

ALT = {"q4": "q8", "q8": "q4"}
DATA = "other_size.csv.gz"
META = "reference_inputs.json"
OUTPUT = "reference.csv"
HEADER = ["model", "reference", "case", "first", "last"]


def inputs(folder):
    return {
        name: run.file_hash(folder / name)
        for name in (DATA, "provenance.json", actions.META, proxies.META)
    }


def export(raw, folder):
    analyze.verify(folder)
    record = json.loads((folder / "provenance.json").read_text())["models"]

    def opening(m):
        if acquisition.check(raw, m) != record[m]:
            raise ValueError("Source mismatch")
        return ag.raw(raw, m)[0]["test"]

    def lines():
        for g, other in ALT.items():
            teachers = [opening(m) for m in design.SOURCES[other]]
            for m in design.CANDIDATES[g]:
                values = ag.against(opening(m), teachers)[:, 2]
                score = values.mean(axis=(2, 4, 5)) @ ag.CONTRAST[2]
                for i in range(48):
                    yield [m, other, i, *map(ag.fmt, score[i])]
            ag.f.features.cache_clear()

    ag.compressed(folder / DATA, HEADER, lines())
    run.write_json(folder / META, inputs(folder))


def load(folder):
    baseline = {m: x[:, :, 2, 2] for m, x in actions.load(folder)[0].items()}
    external = {m: x[:, :, 2, 2] for m, x in proxies.load(folder).items() if m in baseline}
    other = {m: np.full((48, 2), np.nan) for m in baseline if m[:2] in ALT}
    if inputs(folder) != json.loads((folder / META).read_text()):
        raise ValueError("Changed inputs")
    with gzip.open(folder / DATA, "rt", newline="") as source:
        reader = csv.reader(source)
        if next(reader) != HEADER:
            raise ValueError("Bad reference schema")
        for m, g, i, x, y in reader:
            if ALT[m[:2]] != g or not 0 <= int(i) < 48 or not np.isnan(other[m][int(i)]).all():
                raise ValueError("Wrong or duplicate comparison")
            other[m][int(i)] = float(x), float(y)
    if not all(np.all(abs(z) <= 1) for z in other.values()):
        raise ValueError("Missing scores")
    return baseline, external, other


def describe(label, z):
    if z.shape != (48, 2) or not np.isfinite(z).all():
        raise ValueError("Expected both instructions")
    y = z.mean(axis=1, keepdims=True)
    s = stats.summary(y)
    first, last = z.mean(0)
    record = {key: s[key] for key in ("mean", "low", "high")}
    record.update(first=first, last=last)
    if label != "change":
        record["positive"] = min(first, last, s["low"]) > stats.EPS / 100
    return {label + "_" + k: v for k, v in record.items()}


def results(baseline, external, other):
    rows, bootstrap = [], []
    for a, b, role in stats.SPECS["A"]:
        original = baseline[a] - baseline[b]
        for label, values in (("external", external), ("other_size", other)):
            if label == "other_size" and a[:2] not in ALT:
                continue
            compare = values[a] - values[b]
            change = original - compare
            rows.append(
                dict(
                    left=a,
                    right=b,
                    role=role,
                    reference=label,
                    **describe("same", original),
                    **describe("substitute", compare),
                    **describe("change", change),
                )
            )
            bootstrap.append(stats.bootstrap(change.mean(axis=1, keepdims=True)))
    if len(rows) != 27:
        raise ValueError("Incomplete reference families")
    widths = actions.bands(np.array([r["change_mean"] for r in rows]), np.column_stack(bootstrap))
    for r, w in zip(rows, widths, strict=True):
        r.update(band_low=r["change_mean"] - w, band_high=r["change_mean"] + w)
    return [stats.to_points(item) for item in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--export", action="store_true")
    parser.add_argument("--root", type=Path, default=ag.OUT)
    parser.add_argument("--raw", type=Path, default=run.RUNS / design.NAME)
    args = parser.parse_args()
    if args.export:
        export(args.raw, args.root)
        return
    rows = results(*load(args.root))
    with tempfile.TemporaryDirectory() as dest:
        file = Path(dest) / OUTPUT
        ag.plain(file, list(rows[0]), [r.values() for r in rows])
        target = args.root / OUTPUT
        if args.write:
            target.write_bytes(file.read_bytes())
        elif target.read_bytes() != file.read_bytes():
            raise ValueError("Changed paired comparisons")
    print("Verified", len(rows), "paired reference changes.")


if __name__ == "__main__":
    main()
