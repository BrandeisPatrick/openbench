"""Post hoc selection audit holding blocks and replies fixed. No execution of replies."""

import argparse
import csv
from itertools import combinations, product

import numpy as np

from experiments.delivery import assess, parse
from experiments.delivery import run as transfer
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, release

from . import design as d
from . import readers, run

FILE = "selection_flags.csv"
META = "selection_inputs.json"
EXTRA = ("eligible", "first_closed", "last_closed", "unclosed_tail", "pair_matches")
HEADER = ("panel", "model", "case", "spec", "draw", *EXTRA)
RULES = ("function", "strict", "commonmark", "last_pair", "first_closed", "last_closed")
FAMILY = 63
DRAWS = 200_000


def eligible(text):
    """Same eligible blocks as strict. Vary which is selected."""
    chunks = list(parse.blocks(text.strip()))
    blocks = [b for b, closed, lang in chunks if closed and lang in parse.PYTHON]
    first = bool(blocks and parse.parseable(blocks[0]))
    last = bool(blocks and parse.parseable(blocks[-1]))
    tail = bool(blocks and not chunks[-1][1])
    selected = readers.last_pair(text)
    matches = sum("\x60" * 3 in z for z in text.split("\n")) >= 2 and selected in blocks
    return (len(blocks), int(first), int(last), int(tail), int(matches))


def private():
    for which, panel in ((assess.A, "first"), (assess.B, "transfer")):
        data, _ = assess.primary_data() if panel == "first" else transfer.load()
        for (v, i, s, b, n, p), key in assess.observations(which):
            if v in d.VERSIONS and (n, p) == (512, "standard"):
                yield [panel, v, i, s, b, *eligible(data[key]["text"])]
        del data
    for part in range(4):
        data, _ = run.load(part)
        for k in d.cells(part):
            v, i, t, s, b, flip = k
            if not flip and t == 1:
                yield ["matched", v, i, s, b, *eligible(data[d.key(k)]["text"])]
        del data


def manifest(out):
    return {
        "files": {f: release.F(out / f) for f in (FILE, readers.META, readers.OBS)},
        "sources": {
            f: release.F(d.ROOT / f)
            for f in ("selection.py", "selection.md", "readers.py", "../delivery/parse.py")
        },
    }


def export(out=d.OUT):
    records = sorted(private())
    if len(records) != 3456:
        raise ValueError("Missing coding replies")
    calibrate.save_csv(out / FILE, HEADER, records, True)
    calibrate.save_json(out / META, manifest(out), True)


def read(out):
    calibrate.save_json(out / META, manifest(out), False)
    known = readers.read(out)
    data = {}
    with (out / FILE).open(newline="") as f:
        stream = csv.reader(f)
        if next(stream) != list(HEADER):
            raise ValueError("Unexpected columns")
        for r in stream:
            panel, v, i, s, b, *y = r
            key = panel, v, int(i), int(s), int(b)
            if key in data:
                raise ValueError("Duplicate key")
            source = known[*key, 512, "standard"]
            count, first, last, tail, match = map(int, y)
            strict = source[1]
            if not (
                count >= 0
                and {first, last, tail, match} <= {0, 1}
                and max(first, last) <= strict
                and (count or not (strict or tail or match))
                and (count != 1 or strict == first == last)
                and (not match or source[3] <= strict)
            ):
                raise ValueError("Inconsistent selected block")
            data[key] = (*source[:4], first, last, count, tail, match)
    if len(data) != 3456:
        raise ValueError("Incomplete panel")
    return data


def resample(matrix, draws=DRAWS):
    n = matrix.shape[0]
    if n not in (48, 96) or matrix.shape != (n, 21):
        raise ValueError("Expected six losses and fifteen paired differences")
    rng = np.random.default_rng(22122026)
    boot = np.empty((draws, matrix.shape[1]))
    for start in range(0, draws, 256):
        batch = min(draws - start, 256)
        idx = rng.integers(n // 4, size=(batch, 4, n // 4)) + np.arange(4)[None, :, None] * (n // 4)
        idx += np.arange(batch)[:, None, None] * n
        weights = np.bincount(idx.ravel(), minlength=n * batch).reshape(batch, n)
        boot[start : start + batch] = weights @ matrix / n
    q = 0.025 / FAMILY
    return np.column_stack(
        [matrix.mean(axis=0), *np.quantile(boot, [0.025, 0.975, q, 1 - q], axis=0)]
    )


def summary(data):
    tests = []
    counts = []
    for panel, n in readers.PANELS.items():
        draws = 2 if n == 96 else 1
        keys = product(d.VERSIONS, range(n), range(2), range(draws))
        x = np.array([data[panel, *k] for k in keys], int).reshape(4, n, 2 * draws, 9)
        for v, values in zip(d.VERSIONS, x, strict=True):
            rows = values.reshape(-1, 9)
            _, strict, _, pair, first, last, nblocks, unclosed, match = rows.T
            miss = (strict == 1) & (pair == 0)
            auxiliary = [
                (nblocks > 1).sum(),
                miss.sum(),
                ((pair == 1) & (strict == 0)).sum(),
                (miss & (unclosed == 1)).sum(),
                (miss & (match == 1)).sum(),
                ((first == 1) & (last == 0)).sum(),
                ((first == 0) & (last == 1)).sum(),
            ]
            counts.append([panel, v, len(rows), *rows[:, :6].sum(axis=0), *auxiliary])
        g = 100 * (x[1, :, :, :6] - x[2, :, :, :6]).mean(axis=1)
        changes = {(rule, "none"): g[:, m] for m, rule in enumerate(RULES)}
        for a, b in combinations(range(6), 2):
            changes[RULES[a], RULES[b]] = g[:, a] - g[:, b]
        result = resample(np.column_stack(list(changes.values())))
        for (a, b), values in zip(changes, result, strict=True):
            tests.append([panel, a, b, *fmt(values), FAMILY, DRAWS])
    return counts, tests


def check(out=d.OUT, write=False):
    counts, tests = summary(read(out))
    if len(tests) != FAMILY:
        raise ValueError("Changed multiplicity")
    calibrate.save_csv(
        out / "selection_counts.csv",
        (
            "panel",
            "model",
            "n",
            *RULES,
            "multiple",
            "strict_only_vs_pair",
            "pair_only_vs_strict",
            "miss_with_tail",
            "miss_on_eligible",
            "first_only_vs_last",
            "last_only_vs_first",
        ),
        counts,
        write,
    )
    calibrate.save_csv(
        out / "selection_contrasts.csv",
        (
            "panel",
            "rule",
            "minus",
            "mean",
            "low",
            "high",
            "adjusted_low",
            "adjusted_high",
            "k",
            "draws",
        ),
        tests,
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", action="store_true", help="Use existing private coding replies locally"
    )
    args = p.parse_args()
    if args.export:
        export()
    check(write=args.export)
    print("Verified all six rules on 3,456 replies with 63 sensitivity comparisons.")
