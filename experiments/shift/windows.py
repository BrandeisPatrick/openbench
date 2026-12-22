"""Exploratory window-length checks and paired comparisons prompted by manuscript review."""

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from experiments.delivery import assess
from experiments.delivery import design as code
from experiments.replication import aggregate as ag

from . import baseline, calibrate, release
from . import design as d
from . import measure as m

NAMES = (
    "length_items.csv",
    "length_inputs.json",
    "length_sensitivity.csv",
    "paired_checks.csv",
    "marker_checks.csv",
)
FIELDS = ("j_left", "j_middle", "j_right", "excess", "mmd_left", "mmd_middle", "mmd_right")
HEADER = ("case", "min_all", "min_code", "width", *FIELDS)
LENGTHS = (32, 64, 128)
REPORT = ("width", "scope", "n", "measure", "mean", "low", "high")
GAPS = ("sample", "quantity", "n", "mean", "low", "high")
CHECKS = (
    "model",
    "solve",
    "short_solve",
    "early_short",
    "early_long",
    "heading_first",
    "heading_second",
    "capped_missing",
    "have_def",
    "lack_return",
)


def measure(texts, width):
    if width not in LENGTHS:
        raise ValueError("Unspecified width")
    part = (
        texts
        if width == 128
        else release.translated(texts, lambda x: unicodedata.normalize("NFKC", x).strip()[:width])
    )
    score = m.Situation(part)
    w = score.window(0, 1, 2, 3)
    vals = [w[1], w[0], w[2], w[3]]
    for j in range(3):
        vals.append(
            float(np.mean([baseline.mmd(part[j, 1, s], part[j + 1, 1, s]) for s in range(2)]))
        )
    return vals


def window_rows(data):
    for i in range(96):
        texts = np.stack([release.extract(data, i, v) for v in release.FOUR])
        lengths = np.array([len(unicodedata.normalize("NFKC", v).strip()) for v in texts.flat])
        summary = [i, lengths.min(), lengths.reshape(4, 3, 2, 2)[:, 1].min()]
        for width in LENGTHS:
            yield [*summary, width, *ag.fmt(measure(texts, width))]


def provenance(out):
    return {
        "sha256": release.F(out / NAMES[0]),
        "sources": {
            k: release.F(d.ROOT / k)
            for k in (
                "windows.py",
                "results/opus_inputs.json",
                "results/open_inputs.json",
                "../delivery/results/discovery_inputs.json",
            )
        },
    }


def export(out=d.OUT):
    data, _ = assess.primary_data()
    out.mkdir(exist_ok=True, parents=True)
    calibrate.save_csv(out / NAMES[0], HEADER, window_rows(data), True)
    calibrate.save_json(out / NAMES[1], provenance(out), True)


def lengths(out, responses):
    if json.loads((out / NAMES[1]).read_text()) != provenance(out):
        raise ValueError("Mismatched window analysis")
    originals = release.load_items(d.OUT / release.NAMES[1])[release.MAIN]
    values = {width: np.zeros((96, len(FIELDS))) for width in LENGTHS}
    shortest = np.zeros((96, 2), int)
    with (out / NAMES[0]).open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(HEADER):
            raise ValueError("Invalid measurement header")
        for i, r in enumerate(originals):
            by_task = np.array(
                [
                    [
                        responses[v, i, t, s, b]["characters"]
                        for v in release.FOUR
                        for s, b in np.ndindex(2, 2)
                    ]
                    for t in range(3)
                ]
            )
            shortest[i] = by_task.min(), by_task[1].min()
            for w in LENGTHS:
                row = next(reader, [])
                if row[:4] != list(map(str, [i, *shortest[i], w])) or len(row) != len(HEADER):
                    raise ValueError("Mismatched problem or lengths")
                values[w][i] = row[4:]
                a, b, c, e = values[w][i, :4]
                if not np.isfinite(values[w][i]).all() or abs(b - (a + c) / 2 - e) > 1e-9:
                    raise ValueError("Inconsistent values")
            original = [
                r[k]
                for k in (
                    "left",
                    "middle",
                    "right",
                    "excess",
                    "mmd_code_47_48",
                    "mmd_code_48_5",
                    "mmd_code_5_55",
                )
            ]
            if not np.allclose(values[128][i], original, atol=1e-9, rtol=0):
                raise ValueError("Did not recover the primary measures")
        if next(reader, None) is not None:
            raise ValueError("Trailing row")
    return values, shortest


def report(values, shortest, parsed):
    weights = m.weights(96)
    bymodel = defaultdict(list)
    for (v, i, *_), q in parsed.items():
        bymodel[v, i].append(q["function"])
    z = np.array([[np.mean(bymodel[k, i]) * 100 for k in release.FOUR] for i in range(96)])
    for width, data in values.items():
        for label, row in zip(FIELDS, m.bootstrap(data, weights), strict=True):
            yield [width, "all", 96, label, *ag.fmt(row)]
        for j, label in enumerate(("complete", "complete_code")):
            keep = shortest[:, j] >= width
            if not keep.any():
                continue
            scope = FIELDS[:4] if j == 0 else FIELDS[4:]
            for k in scope:
                yield [
                    width,
                    label,
                    sum(keep),
                    k,
                    *ag.fmt([data[keep, FIELDS.index(k)].mean()]),
                    "",
                    "",
                ]
            if j:
                for k, name in enumerate(("left", "middle", "right")):
                    gap = (z[keep, k] - z[keep, k + 1]).mean()
                    yield [width, label, sum(keep), "loss_" + name, *ag.fmt([gap]), "", ""]


def paired():
    open_data = calibrate.load(d.OUT)
    idx = calibrate.SCORES.index("switch_excess")
    for panel in ("new", "repeat"):
        w = m.weights(calibrate.ncase(panel))
        for omit in (None, "q2", "q4", "q9"):
            sizes = [k for k in ("q2", "q4", "q9") if k != omit]
            diff = np.mean(
                [
                    open_data[panel, "mean_sum", k][:, idx]
                    - open_data[panel, "base_label80", k][:, idx]
                    for k in sizes
                ],
                axis=0,
            )
            name = "merge_minus_student" + ("_omit_" + omit if omit else "")
            yield [panel, name, len(diff), *ag.fmt(m.bootstrap(diff[:, None], w)[0])]
    rows = release.load_items(d.OUT / release.NAMES[1])[release.MAIN]
    for a, b in (("48", "5"), ("5", "55"), ("48", "55")):
        for task in ("a_solve", "a_code", "a_rewrite", "c"):
            z = np.array([v[task + "_" + b] - v[task + "_" + a] for v in rows])
            yield [
                "api",
                task + "_" + a + "_" + b,
                len(z),
                *ag.fmt(m.bootstrap(z[:, None], m.weights(96))[0]),
            ]


def counts(features, parsed):
    for version in d.VERSIONS:
        counts = Counter()
        for (v, _i, t, s, _b), q in features.items():
            if v != version:
                continue
            if t == 0:
                counts["solve"] += 1
                counts["short_solve"] += 1 - q["reached128"]
                counts["early_long" if q["reached128"] else "early_short"] += q["number_first"]
            if t == 2:
                counts["heading_first" if s == 0 else "heading_second"] += q["heading"]
        for (v, *_), record in parsed.items():
            if v == version and record["cap"] and not record["function"]:
                counts["capped_missing"] += 1
                counts["have_def"] += record["contains_def"]
                counts["lack_return"] += 1 - record["contains_return"]
        yield [version, *[counts[name] for name in CHECKS[1:]]]


def check(out=d.OUT, write=False):
    parsed = assess.load(assess.A, code.OUT)
    raw = json.loads((d.OUT / release.NAMES[2]).read_text())["acquisition"]
    responses = release.load_markers(d.OUT / release.NAMES[0], raw)
    data, minimum = lengths(out, responses)
    calibrate.save_csv(out / NAMES[2], REPORT, report(data, minimum, parsed), write)
    calibrate.save_csv(out / NAMES[3], GAPS, paired(), write)
    calibrate.save_csv(out / NAMES[4], CHECKS, counts(responses, parsed), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export()
    check(write=args.export)
    print("Reproduced window, marker and paired control checks.")
