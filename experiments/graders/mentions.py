"""Independent numerical mentions on the same replies. These are not accuracy labels."""

import argparse
import csv
import re
from collections import defaultdict
from decimal import Decimal
from functools import cache
from pathlib import Path
from statistics import mean

from experiments.confirm import design as other
from experiments.shift import design as first

from . import answers, checker, opus, regrade
from .collect import encode
from .data import ROOT, pct
from .design import file_hash

FIELDS = ("last", "last_three", "any", "last_line", "marked")
HEAD = (
    "panel",
    "model",
    "case",
    "wording",
    "draw",
    "in_question",
    *FIELDS,
    "other_keys",
    *["other_" + name for name in FIELDS],
)
SOURCE = ROOT / "mentions.csv"
HASH = "d44ea11d2d75e0a49d380cc2671f025d4192dbc1beda4cdaeb540d0a195de4a6"
TOKEN = re.compile(r"(?<!\d)[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")


def numbers(s):
    return [Decimal(k.replace(",", "")) for k in TOKEN.findall(s.replace("\N{MINUS SIGN}", "-"))]


@cache
def finite():
    return {
        (name, i): Decimal(k)
        for name, v in answers.keys().items()
        for i, k in enumerate(v)
        if checker.is_number(k)
    }


@cache
def context(name, i, w):
    here = finite()[name, i]
    others = tuple(
        k for (a, j), k in finite().items() if a == name and i // 24 == j // 24 and k != here
    )
    text = first.prompt(i, 0, w) if name == "initial" else other.prompt(i, 0, w, 0)
    return here, others, int(here in numbers(text))


def marked(text):
    """Post hoc sensitivity. The choice of token never uses the answer key."""
    for pattern in (r"\\boxed\{(.+?)\}", r"\*\*(.+?)\*\*"):
        spans = [nums for t in re.findall(pattern, text) if (nums := numbers(t))]
        if spans:
            return spans[-1] if len(spans[-1]) == 1 else []
    return []


def score(key, text):
    name, _, i, w, _ = key
    here, others, seen = context(name, i, w)
    nums = numbers(text)
    last = numbers(text.rstrip().splitlines()[-1]) if text.strip() else []
    windows = (nums[-1:], nums[-3:], nums, last, marked(text))
    return (
        *key,
        seen,
        *(int(here in v) for v in windows),
        len(others),
        *(sum(x in v for x in others) for v in windows),
    )


def reduce_archive(folder):
    rows = sorted(
        score(k, v["text"]) for k, v in regrade.original(folder) if (k[0], k[2]) in finite()
    )
    return encode(HEAD, rows)


def reports():
    if file_hash(SOURCE) != HASH:
        raise ValueError("Changed mentions")
    left = {k: v for k, v in opus.observations().items() if (k[0], k[2]) in finite()}
    by = defaultdict(list)
    with SOURCE.open(newline="") as f:
        it = csv.reader(f)
        if tuple(next(it)) != HEAD:
            raise ValueError("Wrong header")
        for panel, m, i, w, d, mentioned, *fields in it:
            key = panel, m, int(i), int(w), int(d)
            flag = left.pop(key)
            values = list(map(int, fields))
            size = len(FIELDS)
            hits, n, wrong = values[:size], values[size], values[size + 1 :]
            _, others, seen = context(panel, int(i), int(w))
            if (
                int(mentioned) != seen
                or n != len(others)
                or len(hits) != len(FIELDS)
                or set(hits) - {0, 1}
            ):
                raise ValueError("Wrong mention flags or controls")
            for h in (hits, wrong):
                if not (0 <= h[0] <= h[1] <= h[2] <= n and 0 <= h[3] <= h[2] and 0 <= h[4] <= h[2]):
                    raise ValueError("Incompatible mention counts")
            for subset in ["all", *(["absent"] if not seen else [])]:
                for name, found, z in zip(FIELDS, hits, wrong, strict=True):
                    by[panel, m, subset, name].append((flag.passed, found, z / n, flag.cap))
    if left:
        raise ValueError("Missing records")
    out = []
    for key, r in sorted(by.items()):
        out.append(
            (
                *key,
                len(r),
                sum(s for s, h, q, c in r),
                sum(h for s, h, q, c in r),
                sum(h * (1 - s) for s, h, q, c in r),
                sum(s * (1 - h) for s, h, q, c in r),
                sum(h * (1 - s) * (1 - c) for s, h, q, c in r),
                pct(mean(q for s, h, q, c in r)),
            )
        )
    return {
        "mentions.csv": encode(
            (
                "panel",
                "model",
                "sample",
                "window",
                "draws",
                "program_pass",
                "found",
                "found_on_fail",
                "missing_on_pass",
                "found_on_fail_uncapped",
                "other_pct",
            ),
            out,
        )
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    table = reduce_archive(args.runs)
    if args.export:
        with args.export.open("xb") as f:
            f.write(table)
    elif table != SOURCE.read_bytes():
        raise ValueError("Changed reply reduction")
    print("Verified", len(table.splitlines()) - 1, "sets of numerical mentions.")
