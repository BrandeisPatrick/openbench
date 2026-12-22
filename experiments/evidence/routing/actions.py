"""Exploratory task contrasts with an adjustment for overall teacher preferences."""

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from .. import run
from . import aggregate as ag
from . import analyze, design
from . import routing_stats as stats
from . import run as acquisition

DATA = "wordings.csv.gz"
META = "action_inputs.json"
OUTPUT = "actions.csv"
HEADER = ["model", "case", "wording", *(f"{a}_{b}" for a in design.DOMAINS for b in design.DOMAINS)]
MEASURES = ("assigned", "interaction")


def contrasts(matrix):
    """For each reference, compare its advantage on its task to the other actions."""
    if matrix.shape[-2:] != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Need a 3 by 3 similarity matrix")
    assigned = np.diagonal(matrix, axis1=-2, axis2=-1)
    interaction = (3 * assigned - matrix.sum(-2)) / 2
    return np.stack((assigned, interaction), axis=-1)


def center(k):
    return k @ ag.CONTRAST


def inputs(folder):
    return {file: run.file_hash(folder / file) for file in (DATA, "provenance.json")}


def export(raw, folder):
    analyze.verify(folder)
    record = json.loads((folder / "provenance.json").read_text())["models"]

    def opening(m):
        if acquisition.check(raw, m) != record[m]:
            raise ValueError("Source mismatch")
        return ag.raw(raw, m)[0]["test"]

    def lines():
        for g in design.GROUPS:
            teachers = [opening(t) for t in design.SOURCES[g]]
            for m in design.CANDIDATES[g]:
                mat = ag.against(opening(m), teachers)
                values = center(mat.mean(axis=(3, 5, 6))).transpose(0, 2, 1, 3)
                for i, u in np.ndindex(48, 2):
                    yield [m, i, u, *map(ag.fmt, values[i, u].ravel())]
            ag.f.features.cache_clear()

    ag.compressed(folder / DATA, HEADER, lines())
    run.write_json(folder / META, inputs(folder))


def load(folder):
    kernels, checks, _ = analyze.unpack(folder)
    if inputs(folder) != json.loads((folder / META).read_text()):
        raise ValueError("Action data changed")
    words = {m: np.full((48, 2, 3, 3), np.nan) for m in ag.WITH_TEACHERS}
    with gzip.open(folder / DATA, "rt", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("Wrong action schema")
        for m, i, w, *items in reader:
            if not 0 <= int(i) < 48 or w not in ("0", "1") or len(items) != 9:
                raise ValueError("Unexpected action row")
            x = words[m][int(i), int(w)]
            if not np.isnan(x).all():
                raise ValueError("Duplicate situation")
            x[:] = np.array(items, dtype=float).reshape(3, 3)
            if not np.all(abs(x) <= 1) or not np.allclose(x.sum(1), 0, rtol=0, atol=2e-12):
                raise ValueError("Invalid centered advantage")
    for m, block in words.items():
        expected = center(kernels["A", m][:, 0].mean(-1))
        if not np.allclose(block.mean(1), expected, rtol=0, atol=2e-12):
            raise ValueError("Different average task data")
        if not np.allclose(
            np.trace(block, axis1=2, axis2=3) / 3, checks["A", m][:, :2], rtol=0, atol=2e-12
        ):
            raise ValueError("Wording estimates do not match")
    return words, kernels


def bands(estimates, boot):
    if boot.shape != (stats.RESAMPLES, len(estimates)) or not np.isfinite(boot).all():
        raise ValueError("Need paired finite resamples")
    spread = boot.std(axis=0, ddof=1)
    spread[np.ptp(boot, axis=0) < 1e-14] = 0
    z = np.divide(boot - estimates, spread, out=np.zeros_like(boot), where=spread != 0)
    multiplier = np.sort(abs(z).max(axis=1))[9499]
    return multiplier * spread


def results(words, kernels):
    labels = []
    values = []
    reps = []
    for arm in ag.TAGS:
        for a, b, role in stats.SPECS[arm]:
            raw = kernels[arm, a] - kernels[arm, b]
            z = contrasts(center(raw.mean(-1)))
            if not np.allclose(z[..., 0], stats.contrasts(raw).mean(-1), rtol=0, atol=2e-12):
                raise ValueError("Original task scores differ")
            wording = contrasts(words[a] - words[b]).mean(0) if arm == "A" else None
            for t, v in np.ndindex(3, 2):
                key = dict(
                    test=arm,
                    left=a,
                    right=b,
                    role=role,
                    action=design.DOMAINS[t],
                    measure=MEASURES[v],
                )
                x = z[:, :, t, v]
                r = stats.summary(x)
                first, last = "", ""
                if arm == "A":
                    first, last = wording[:, t, v]
                    if abs((first + last) / 2 - r["mean"]) > 2e-12:
                        raise ValueError("Different wording means")
                    values.append(r["mean"])
                    reps.append(stats.bootstrap(x))
                labels.append(dict(**key, **r, first=first, last=last, band_low="", band_high=""))
    if len(values) != 90 or len(labels) != 222:
        raise ValueError("Incomplete action comparison")
    radii = bands(np.array(values), np.stack(reps, axis=1))
    for row, width in zip(labels[: len(values)], radii, strict=True):
        if row["test"] != "A":
            raise ValueError("Band outside teacher panel")
        row.update(band_low=row["mean"] - width, band_high=row["mean"] + width)
    return [stats.to_points(r) for r in labels]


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
            raise ValueError("Different action estimates")
    print("Verified", len(rows), "exploratory action contrasts.")


if __name__ == "__main__":
    main()
