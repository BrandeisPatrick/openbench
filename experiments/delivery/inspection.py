"""Diagnostic for parseable return expressions cut inside an identifier. No execution."""

import argparse
import ast
import csv
import hashlib
import json
import re
import textwrap
import warnings
from collections import Counter

from experiments.shift import calibrate
from experiments.shift import design as main

from . import assess, parse
from . import design as d

STRATA = {"47": 1, "48": 6, "5": 15, "55": 10}
HEADER = ("release", "parser", "pool", "sample", "both_yes", "both_no", "ambiguous", "disagree")
FILES = ("review_sample.csv", "cut_items.csv", "cut_inputs.json", "cut_summary.csv")
FIELDS = ("model", "case", "spec", "draw", "ends_name", "suspect_prefix")
REPORT = (
    "model",
    "n",
    "extracted",
    "capped_extracted",
    "ends_name",
    "suspect_prefix",
    "after_flag",
    "after_excluding_names",
)


def potential_cut(text):
    """Screen a capped success for an unresolved trailing name in the return expression."""
    match = re.search(r"\b([A-Za-z_]\w*)\Z", text.strip())
    if not match:
        return False, False
    last = match.group(1)
    for snippet in parse.definitions(text.strip()):
        if not "\n".join(text.strip().expandtabs(8).splitlines()).endswith(
            snippet
        ) or not parse.parseable(snippet):
            continue
        source = textwrap.dedent(snippet).strip()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
        names = set()
        returns = False
        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                names.add(node.arg)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            if (
                isinstance(node, ast.Return)
                and node.value is not None
                and node.end_lineno == len(source.splitlines())
                and (node.end_col_offset == len(source.splitlines()[-1].encode()))
            ):
                returns = returns or any(
                    isinstance(v, ast.Name) and v.id == last for v in ast.walk(node.value)
                )
        if returns:
            return True, last not in names and any(k.startswith(last) for k in names)
    return False, False


def restricted(data):
    return {cell: q for cell, q in data.items() if cell[0] in STRATA and q["cap"] and q["function"]}


def provenance(out):
    return {
        n: assess.F(p)
        for n, p in {
            "implementation": d.ROOT / "inspection.py",
            "base": d.OUT / "discovery_inputs.json",
            "cutoff": out / FILES[1],
        }.items()
    }


def export(out=d.OUT):
    records, _ = assess.primary_data()
    data = assess.load(assess.A, d.OUT)
    table = []
    for v, i, s, b, _n, _p in restricted(data):
        text = records[main.key(v, i, 1, s, b)]["text"]
        table.append([v, i, s, b, *map(int, potential_cut(text))])
    calibrate.save_csv(out / FILES[1], FIELDS, table, True)
    calibrate.save_json(out / FILES[2], provenance(out), True)


def sample(data):
    def rank(t):
        key = "/".join(map(str, t[:4]))
        return hashlib.sha256(("delivery-review-v1/" + key).encode()).hexdigest()

    for model, n in STRATA.items():
        for label in (0, 1):
            pool = [
                t for t, x in data.items() if t[0] == model and x["cap"] and x["function"] == label
            ]
            yield model, label, len(pool), sorted(pool, key=rank)[:n]


def validate_sample(data):
    with (d.OUT / FILES[0]).open(newline="") as f:
        r = csv.reader(f)
        if next(r) != list(HEADER):
            raise ValueError("Wrong sample schema")
        for model, label, n, picks in sample(data):
            row = next(r, [])
            if len(row) != len(HEADER) or row[:4] != [model, str(label), str(n), str(len(picks))]:
                raise ValueError("Unexpected sample")
            counts = list(map(int, row[4:]))
            if min(counts) < 0 or sum(counts) != len(picks):
                raise ValueError("Unbalanced tabulation")
        if next(r, None) is not None:
            raise ValueError("Extra stratum")


def check(out=d.OUT, write=False):
    data = assess.load(assess.A, d.OUT)
    validate_sample(data)
    if json.loads((out / FILES[2]).read_text()) != provenance(out):
        raise ValueError("Changed inputs")
    ending, prefix = Counter(), Counter()
    with (out / FILES[1]).open(newline="") as f:
        rows = csv.reader(f)
        if next(rows) != list(FIELDS):
            raise ValueError("Wrong schema")
        for ix in restricted(data):
            row = next(rows, [])
            if row[:4] != list(map(str, ix[:4])) or len(row) != 6:
                raise ValueError("Unexpected response")
            a, b = map(int, row[-2:])
            if not 0 <= b <= a <= 1:
                raise ValueError("Invalid flags")
            ending[ix[0]] += a
            prefix[ix[0]] += b
        if next(rows, None) is not None:
            raise ValueError("Extra reply")
    table = []
    for model in STRATA:
        q = [v for k, v in data.items() if k[0] == model]
        yes = sum(v["function"] for v in q)
        capped = sum(v["cap"] * v["function"] for v in q)
        table.append(
            [
                model,
                len(q),
                yes,
                capped,
                ending[model],
                prefix[model],
                yes - prefix[model],
                yes - ending[model],
            ]
        )
    calibrate.save_csv(out / FILES[3], REPORT, table, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export()
    check(write=args.export)
    print("Verified stratified audit counts and truncated-name checks.")
