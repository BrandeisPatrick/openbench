"""Validation of compressed grade vectors, training counts and extracted benchmark scores."""

import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal
from functools import cache
from statistics import mean

from . import design as d
from .collect import HEADER, encode

ROOT = d.ROOT
OUT = ROOT / "results"
TOTAL = 516_499
REPLIES = 1_209_403
PAIR = 420_305
AGREED = 294_551
METRICS = {
    "machine": (613535, 238951),
    "llama": (602766, 308391),
    "reparsed": (679358, 266654),
}
KEYS = tuple(METRICS)


def pct(x):
    return f"{100 * x:.8f}"


@cache
def archive():
    book = json.loads((ROOT / "archive.json").read_text())
    raw = gzip.decompress((ROOT / "openr1.csv.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != book["r1"]["counts_plain_sha256"]:
        raise ValueError("Changed grade archive")
    if d.file_hash(ROOT / "exposure.csv") != book["training"]["counts_sha256"]:
        raise ValueError("Changed training counts")
    groups = []
    source = csv.reader(io.StringIO(raw.decode()))
    if tuple(next(source)) != HEADER:
        raise ValueError("Changed header")
    seen = set()
    for row in source:
        shard, origin, kind, ok, n, m, j, p, w = row
        k, mass = int(n), int(w)
        if k not in range(1, 9) or ok not in ("0", "1") or not origin or not kind or mass <= 0:
            raise ValueError("Invalid row")
        if any(len(v) != k or set(v) - set("01x") for v in (m, j, p)):
            raise ValueError("Malformed grade vector")
        key = (int(shard), origin, kind, int(ok), k, m, j, p)
        if key in seen or key[0] not in range(39):
            raise ValueError("Repeated or invalid group")
        seen.add(key)
        groups.append((*key, mass))
    if len(book["r1"]["files"]) != 39:
        raise ValueError("Missing files")
    for i, file in enumerate(book["r1"]["files"]):
        chunk = [r for r in groups if r[0] == i]
        if (
            sum(x[-1] for x in chunk) != file["rows"]
            or hashlib.sha256(encode(HEADER, chunk)).hexdigest() != file["grade_hash"]
        ):
            raise ValueError("Changed shard summary")
    if sum(r[-1] for r in groups) != TOTAL or sum(r[-1] * r[4] for r in groups) != REPLIES:
        raise ValueError("Wrong archive size")
    return tuple(groups)


@cache
def panels():
    cells = defaultdict(Counter)
    for _shard, s, kind, ok, k, m, j, p, n in archive():
        cells["all"][m, j, p] += n
        if k == 2:
            cells["two"][m, j, p] += n
            cells["source/" + s][m, j, p] += n
            cells["type/" + kind][m, j, p] += n
            if ok:
                cells["valid"][m, j, p] += n
        if k > 2:
            cells["long"][m, j, p] += n
            cells["long_first_two"][m[:2], j[:2], p[:2]] += n
        cells["count/" + str(k)][m, j, p] += n
    if sum(cells["two"].values()) != PAIR or sum(complete(cells["two"]).values()) != AGREED:
        raise ValueError("Two-draw panel changed")
    return dict(cells)


def complete(counts):
    return {keys: w for keys, w in counts.items() if "x" not in "".join(keys)}


def coverage():
    out = []
    for label, raw in sorted(panels().items()):
        counts = complete(raw)
        used = sum(counts.values())
        numeric = sum(len(k[0]) * v for k, v in counts.items())
        tab = []
        for i, name in enumerate(KEYS):
            cols = (
                sum(k[i].count("1") * v for k, v in counts.items()),
                sum(v for k, v in counts.items() if "1" in k[i]),
            )
            if label == "all" and cols != METRICS[name]:
                raise ValueError("Disagrees with the card for " + name)
            tab.extend(cols)
        if label == "all" and (used, numeric) != (376956, 944106):
            raise ValueError("Complete label count changed")
        out.append((label, sum(raw.values()), used, numeric, *tab))
    return encode(
        (
            "panel",
            "rows",
            "complete",
            "answers",
            *[f"{k}_{a}" for k in KEYS for a in ("passes", "any")],
        ),
        out,
    )


def published():
    rows = list(csv.DictReader((ROOT / "printed.csv").open()))
    if len(rows) != 23:
        raise ValueError("Unexpected published input")
    baselines = {}
    out = []
    for r in rows:
        key = r["study"], r["base"], r["data"]
        nums = [
            mean(map(Decimal, r[k].split())) if r[k] else None for k in ("hard", "easy", "reported")
        ]
        if r["route"] == "program":
            if key in baselines:
                raise ValueError("Two baselines")
            baselines[key] = nums
            continue
        change = [
            v - b if v is not None else None for v, b in zip(nums, baselines[key], strict=True)
        ]
        h, e, score = change
        gap = h - e if h is not None else None
        flag = ""
        if gap is not None:
            # Reports mostly use two decimals but show 38.3, 33.3 and 30.0 without trailing zeros.
            # The rounding check also allows each such value to have only one decimal of precision.
            flag = (
                "positive"
                if gap > Decimal("0.20")
                else "negative"
                if gap < Decimal("-0.20")
                else "near zero"
            )
        out.append(
            (
                r["study"],
                r["table"],
                r["base"],
                r["data"],
                r["route"],
                r["judge"],
                *nums[:2],
                h,
                e,
                gap,
                flag,
                score,
            )
        )
    return encode(
        (
            "source",
            "table",
            "base",
            "data",
            "route",
            "judge",
            "hard",
            "easy",
            "gain_hard",
            "gain_easy",
            "relative",
            "direction",
            "reported_change",
        ),
        out,
    )


def items():
    from .checker import grades

    counts = Counter()
    g = grades()
    for r in d.examples():
        for f in ("simple", "alternative", "wrong"):
            _, ok, j = g[r.key, f]
            counts[
                r.block, r.family if r.block == "form" else ("listed", "unlisted")[r.side], f, ok, j
            ] += 1
    return encode(
        ("group", "condition", "form", "passed", "forward", "n"),
        [(*k, n) for k, n in sorted(counts.items())],
    )
