"""Post hoc syntax fallback, prompted by failures in the discarded blocks.

Compare the first/last eligible block with the first/last one that ast.parse accepts.
Skip syntax errors, but never skip a parseable block because it lacks a function.
Whitespace checks count parser-recognized tag differences on all closed fences.
"""

import argparse
import csv
import re

import numpy as np

from experiments.delivery import assess, parse
from experiments.delivery import run as transfer
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, release

from . import design as d
from . import run, scope

ITEMS = "fallback_flags.csv"
META = "fallback_inputs.json"
COLS = ("closed", "spaced_tag", "eligible", "parseable", "first_valid", "last_valid")
HEADER = ("panel", "model", "case", "spec", "draw", *COLS)


def flags(text):
    """Compare the scanner with a reader ignoring whitespace before the info tag."""
    original = list(parse.blocks(text.strip()))
    # Inspect only opening delimiters, preserving all block contents and end conditions.
    pairs = []
    active = None
    labels = ("", "")
    for line in text.strip().splitlines():
        if active:
            if re.fullmatch(re.escape(active[0]) + "{" + str(len(active)) + ",}", line.strip()):
                pairs.append(labels)
                active = None
        elif match := parse.OPEN.fullmatch(line):
            fence = match[1]
            if len(set(fence)) != 1:
                continue
            active = fence
            tokens = (match[2] + match[3]).split()
            labels = (match[2].lower(), tokens[0].lower() if tokens else "")
    if [a for a, _ in pairs] != [lang for _, closed, lang in original if closed]:
        raise ValueError("Mismatch scanning fence labels")
    eligible = [scope.tree(b) for b, closed, lang in original if closed and lang in parse.PYTHON]
    valid = [t for t in eligible if t is not None]
    first = bool(valid and scope.names(valid[0]))
    last = bool(valid and scope.names(valid[-1]))
    return [
        len(pairs),
        sum(a != b for a, b in pairs),
        len(eligible),
        len(valid),
        int(first),
        int(last),
    ]


def export(out):
    rows = []
    for which, panel in ((assess.A, "first"), (assess.B, "transfer")):
        data, _ = assess.primary_data() if which == assess.A else transfer.load()
        for (v, i, s, b, n, arm), key in assess.observations(which):
            if v in scope.V and (n, arm) == (512, "standard"):
                rows.append([panel, v, i, s, b, *flags(data[key]["text"])])
        del data
    for p in range(4):
        data, _ = run.load(p)
        for k in d.cells(p):
            v, i, t, s, b, flip = k
            if t == 1 and v in scope.V:
                rows.append(
                    ["opposite" if flip else "matched", v, i, s, b, *flags(data[d.key(k)]["text"])]
                )
        del data
    calibrate.save_csv(out / ITEMS, HEADER, sorted(rows), True)
    calibrate.save_json(out / META, manifest(out), True)


def manifest(out):
    return {name: release.F(out / name) for name in (ITEMS, scope.INPUTS)} | {
        name: release.F(d.ROOT / name)
        for name in ("fallback.py", "scope.py", "../delivery/parse.py")
    }


def read(out):
    old = scope.read(out)
    calibrate.save_json(out / META, manifest(out), False)
    data = {}
    with (out / ITEMS).open(newline="") as fp:
        stream = csv.reader(fp)
        if next(stream) != list(HEADER):
            raise ValueError("Wrong fallback columns")
        for p, v, i, s, b, *remaining in stream:
            key = p, v, int(i), int(s), int(b)
            row = old[key]
            values = list(map(int, remaining))
            n, tags, eligible, usable, a, z = values
            if key in data or not (
                0 <= tags <= n
                and n >= eligible == row["eligible"]
                and eligible >= usable >= row["any"]
                and row["first"] <= a <= row["any"]
                and row["last"] <= z <= row["any"]
                and (usable != eligible or (a, z) == (row["first"], row["last"]))
            ):
                raise ValueError("Unexpected selection")
            data[key] = values
    if old.keys() != data.keys():
        raise ValueError("Missing reply")
    return data


def check(out=d.OUT, write=False):
    data = read(out)
    counts = []
    contrasts = []
    for p, n in scope.PANELS.items():
        draws = 1 if n == 48 else 2
        cells = np.array(
            [data[p, v, i, s, b] for v in scope.V for i, s, b in np.ndindex(n, 2, draws)]
        )
        z = cells.reshape(2, n, 2 * draws, len(COLS))
        for model, counts_v in zip(scope.V, z, strict=True):
            counts.append([p, model, n * 2 * draws, *counts_v.sum(axis=(0, 1))])
        first, last = (z[0, :, :, -2:] - z[1, :, :, -2:]).sum(1).T
        for name, x in (("first", first), ("last", last), ("H", first - last)):
            contrasts.append([p, name, *fmt(scope.exact(x, 2 * draws))])
    calibrate.save_csv(out / "fallback_counts.csv", ("panel", "model", "n", *COLS), counts, write)
    calibrate.save_csv(
        out / "fallback_intervals.csv", ("panel", "rule", "mean", "low", "high"), contrasts, write
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Check existing private replies locally")
    args = p.parse_args()
    if args.export:
        export(d.OUT)
    check(write=args.export)
    print("Verified the offline syntax and tag checks.")
