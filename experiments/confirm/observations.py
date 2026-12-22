"""Convert private model replies to public numeric indicators, one problem at a time."""

import csv
import json
import unicodedata
from itertools import pairwise

import numpy as np

from experiments.delivery import parse
from experiments.evidence.routing import features
from experiments.replication import aggregate
from experiments.shift import baseline, calibrate, measure, release
from experiments.shift import design as original

from . import design as d
from . import run

WIDTHS = (32, 64, 128)
EDGES = tuple(pairwise(d.VERSIONS))
SCORES = (
    "j0",
    "j1",
    "j2",
    *(f"dist{s}{after}_{k}" for s, after, k in np.ndindex(2, 2, 3)),
)
FLAGS = (*parse.MEASURES, "fence_only")
REPLY = (
    "model",
    "case",
    "task",
    "spec",
    "draw",
    "flip",
    "after",
    "stop",
    "input",
    "output",
    "chars",
    *FLAGS,
)
OPEN = ("case", "width", *SCORES)
FILES = ("replies.csv", "openings.csv", "inputs.json")


def source_hashes():
    return {
        name: release.F(d.ROOT / name)
        for name in (
            "protocol.md",
            "situations.tsv",
            "design.py",
            "run.py",
            "observations.py",
            "analysis.py",
            "../replication/design.py",
            "../shift/design.py",
            "../shift/measure.py",
            "../shift/baseline.py",
            "../evidence/routing/features.py",
            "../delivery/parse.py",
            "../delivery/steps.py",
        )
    }


def static(text, stop):
    """When only the closing fence is absent, test the existing block as a whole."""
    bits = parse.flags(text, stop)
    possible = (
        bits[0]
        and not bits[1]
        and any(
            not closed and lang in parse.PYTHON and parse.parseable(block)
            for block, closed, lang in parse.blocks(text.strip())
        )
    )
    return (*bits, int(possible))


def record(cell, row):
    _, i, t, s, _, flip = cell
    after = d.layout()[i][s] ^ flip
    text = row["text"]
    flags = static(text, row["stop"]) if t == 1 else (0,) * len(FLAGS)
    return [
        *cell,
        after,
        row["stop"],
        row["input"],
        row["output"],
        len(unicodedata.normalize("NFKC", text).strip()),
        *flags,
    ]


def opening_rows(i, answers):
    def answer(m, t, s, b, flip=0):
        return unicodedata.normalize("NFKC", answers[d.key((m, i, t, s, b, flip))]["text"]).strip()

    for width in WIDTHS:
        cube = np.empty((4, 3, 2, 2), dtype=object)
        for v, t, s, b in np.ndindex(cube.shape):
            cube[v, t, s, b] = answer(d.VERSIONS[v], t, s, b)[:width]
        kernel = measure.Situation(cube)
        values = [kernel.edge(k, k + 1)[0] for k in range(3)]
        for s, after in np.ndindex(2, 2):
            flip = after ^ d.layout()[i][s]
            pairs = [[answer(v, 1, s, b, flip)[:width] for b in (0, 1)] for v in d.VERSIONS]
            values.extend(baseline.mmd(x, y) for x, y in pairwise(pairs))
        features.features.cache_clear()
        yield [i, width, *aggregate.fmt(values)]


def export(out=d.OUT):
    """No provider calls. Require all four verified parts before measuring any outcomes."""
    validate = run.validate()
    meta = [run.load(p)[1] for p in range(4)]
    if sum(x["cost_usd"] for x in meta) > validate["new_limit_usd"]:
        raise ValueError("Allowance exceeded")
    out.mkdir(parents=True, exist_ok=True)
    flags = []
    openings = []
    for p in range(4):
        raw, receipt = run.load(p)
        if receipt != meta[p]:
            raise ValueError("Archive changed")
        flags.extend(record(c, raw[d.key(c)]) for c in d.cells(p))
        for i in d.cases(p):
            openings.extend(opening_rows(i, raw))
        del raw
    calibrate.save_csv(out / FILES[0], REPLY, flags, True)
    calibrate.save_csv(out / FILES[1], OPEN, sorted(openings), True)
    calibrate.save_json(
        out / FILES[2],
        {
            "order": d.manifest(),
            "acquisition": meta,
            "sources": source_hashes(),
            "files": {f: release.F(out / f) for f in FILES[:2]},
        },
        True,
    )


def read(out=d.OUT):
    meta = json.loads((out / FILES[2]).read_text())
    if (
        meta["sources"] != source_hashes()
        or meta["order"] != d.manifest()
        or meta["files"] != {f: release.F(out / f) for f in FILES[:2]}
        or len(meta["acquisition"]) != 4
    ):
        raise ValueError("Source or input mismatch")
    plan = run.validate()
    data = {}
    total = 0
    with (out / FILES[0]).open(newline="") as fp:
        reader = csv.reader(fp)
        if next(reader) != list(REPLY):
            raise ValueError("Wrong indicator columns")
        for part, receipt in enumerate(meta["acquisition"]):
            if total / 2e6 + plan["batches"][part]["reserve_usd"] > d.LIMIT:
                raise ValueError("Reservation too large")
            amount = 0
            for cell in d.cells(part):
                row = next(reader, [])
                m, i, t, s, _, flip = cell
                if len(row) != len(REPLY) or row[:7] != list(
                    map(str, (*cell, d.layout()[i][s] ^ flip))
                ):
                    raise ValueError("Missing, duplicated or misplaced row")
                stop = row[7]
                ni, no, nchars = map(int, row[8:11])
                bits = dict(zip(FLAGS, map(int, row[11:]), strict=True))
                if (
                    stop not in ("end_turn", "max_tokens", "refusal")
                    or not 0 < ni <= d.INPUT
                    or not 0 <= no <= d.CAP
                    or nchars < 0
                    or not all(b in (0, 1) for b in bits.values())
                ):
                    raise ValueError("Invalid reply")
                if t == 1:
                    if not (
                        bits["closed_function"] <= bits["fence_pair"]
                        and bits["closed_function"] + bits["fence_only"] <= bits["function"]
                        and bits["def128"]
                        <= bits["def256"]
                        <= bits["def512"]
                        <= bits["contains_def"]
                        and bits["cap"] == (stop == "max_tokens")
                        and bits["refused"] == (stop == "refusal")
                        and bits["terminated"] == (stop == "end_turn")
                        and (nchars > 0 or not bits["function"])
                    ):
                        raise ValueError("Inconsistent coding flags")
                elif any(bits.values()):
                    raise ValueError("Non-code flags must be zero")
                data[cell] = {
                    **bits,
                    "stop": stop,
                    "input": ni,
                    "output": no,
                    "chars": nchars,
                }
                amount += original.half_micros(m, ni, no)
            if (
                receipt["cost_usd"] != amount / 2e6
                or receipt["batch"] != part
                or receipt["n"] != len(d.cells(part))
                or len(bytes.fromhex(receipt["sha256"])) != 32
            ):
                raise ValueError("Bad batch receipt")
            total += amount
        if next(reader, None) is not None or total / 2e6 > d.LIMIT:
            raise ValueError("Extra reply or cost overrun")
    vectors = {}
    with (out / FILES[1]).open(newline="") as fp:
        rows = csv.reader(fp)
        if next(rows) != list(OPEN):
            raise ValueError("Wrong opening columns")
        for i in range(96):
            for w in WIDTHS:
                r = next(rows, [])
                if len(r) != len(OPEN) or r[:2] != [str(i), str(w)]:
                    raise ValueError("Mismatched case or width")
                x = np.array(r[2:], float)
                if not np.isfinite(x).all() or np.any(abs(x) > 101):
                    raise ValueError("Invalid kernel values")
                vectors[i, w] = x
        if next(rows, None) is not None:
            raise ValueError("Extra opening record")
    return data, vectors, total / 2e6
