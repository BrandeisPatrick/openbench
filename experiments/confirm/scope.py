"""Descriptive audit of first/last choices, with no execution of generated programs."""

import argparse
import ast
import csv
import re
import textwrap
import warnings
from itertools import product

import numpy as np

from experiments.delivery import assess, parse
from experiments.delivery import run as transfer
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, release

from . import design as d
from . import readers, selection, stress

FILE = "scope_flags.csv"
INPUTS = "scope_inputs.json"
PANELS = {**readers.PANELS, "opposite": 96}
V = stress.MODELS
NAMES = (
    "eligible",
    "first",
    "last",
    "any",
    "capped",
    "refused",
    "rejected_invalid",
    "call",
    "simple_call",
    "cad_first",
    "last_pair",
    "tag_first",
    "tag_last",
    "tag_multiple",
    "reject_plain",
    "invalid_plain",
)
HEADER = ("panel", "model", "case", "spec", "draw", *NAMES)


def tree(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            return ast.parse(textwrap.dedent(code))
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return None


def names(root):
    """Names of the top-level functions meeting the existing static criterion."""
    if root is None:
        return set()
    return {
        node.name
        for node in root.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(isinstance(x, ast.arg) for x in ast.iter_child_nodes(node.args))
        and parse.scope_returns(node)
    }


def audit_call(accepted, rejected):
    if rejected is None:
        return 1, 0, 0
    called = any(
        isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in accepted
        for x in ast.walk(rejected)
    )
    simple = called and all(
        isinstance(x, (ast.Assert, ast.Assign, ast.AnnAssign, ast.Expr)) for x in rejected.body
    )
    return 0, int(called), int(simple)


def cad(text):
    """First tagged Python block as selected by the CADGenBench baseline."""
    match = re.search(r"\x60{3}python\s*\n(.*?)\x60{3}", text, flags=re.DOTALL)
    return match[1].strip() if match else ""


def flags(text, stop):
    pairs = [
        (tree(b), lang) for b, ok, lang in parse.blocks(text.strip()) if ok and lang in parse.PYTHON
    ]
    closed = [node for node, _ in pairs]
    good = [names(t) for t in closed]
    a, z = (bool(good[0]), bool(good[-1])) if good else (False, False)
    tags = [bool(ids) for ids, (_, lang) in zip(good, pairs, strict=True) if lang]
    extra = (0, 0, 0)
    plain = False
    if a != z:
        plain = not pairs[-1 if a else 0][1]
        extra = audit_call(good[0], closed[-1]) if a else audit_call(good[-1], closed[0])
    return [
        len(good),
        int(a),
        int(z),
        int(any(good)),
        int(stop == "max_tokens"),
        int(stop == "refusal"),
        *extra,
        int(parse.parseable(cad(text))),
        int(parse.parseable(readers.last_pair(text))),
        int(bool(tags and tags[0])),
        int(bool(tags and tags[-1])),
        int(len(tags) > 1),
        int(plain),
        int(plain and extra[0]),
    ]


def private():
    for which, panel in ((assess.A, "first"), (assess.B, "transfer")):
        data, _ = assess.primary_data() if panel == "first" else transfer.load()
        for (v, i, s, b, n, arm), key in assess.observations(which):
            if v in V and (n, arm) == (512, "standard"):
                r = data[key]
                yield [panel, v, i, s, b, *flags(r["text"], r["stop"])]
        del data
    for p in range(4):
        data, _ = stress.run.load(p)
        for k in d.cells(p):
            v, i, t, s, b, flip = k
            if t == 1 and v in V:
                r = data[d.key(k)]
                yield ["opposite" if flip else "matched", v, i, s, b, *flags(r["text"], r["stop"])]
        del data


def manifest(out):
    return {
        "data": {
            x: release.F(out / x) for x in (FILE, stress.INPUTS, selection.META, "replies.csv")
        },
        "code": {
            x: release.F(d.ROOT / x)
            for x in ("scope.md", "scope.py", "readers.py", "../delivery/parse.py")
        },
        "first_rule": "33304cf771fc5639144b1df9611e347251052cf8",
    }


def export(out):
    records = sorted(private())
    if len(records) != 2496:
        raise ValueError("Expected 2496 coding replies")
    calibrate.save_csv(out / FILE, HEADER, records, True)
    calibrate.save_json(out / INPUTS, manifest(out), True)


def read(out):
    calibrate.save_json(out / INPUTS, manifest(out), False)
    earlier = selection.read(out)
    extra = stress.read(out)
    with (out / "replies.csv").open(newline="") as src:
        opposite = {
            (r["model"], int(r["case"]), int(r["spec"]), int(r["draw"])): tuple(
                int(r[k]) for k in ("closed_function", "cap", "refused")
            )
            for r in csv.DictReader(src)
            if r["task"] == "1" and r["flip"] == "1" and r["model"] in V
        }
    data = {}
    with (out / FILE).open(newline="") as f:
        src = csv.reader(f)
        if next(src) != list(HEADER):
            raise ValueError("Wrong columns")
        for panel, v, i, s, b, *y in src:
            idx = v, int(i), int(s), int(b)
            key = panel, *idx
            row = dict(zip(NAMES, map(int, y), strict=True))
            if (
                key in data
                or v not in V
                or row["eligible"] < 0
                or any(row[k] not in (0, 1) for k in NAMES[1:])
            ):
                raise ValueError("Invalid value")
            if panel == "opposite":
                a, z, n = extra["opposite", *idx]
                if (row["any"], row["capped"], row["refused"]) != opposite[idx]:
                    raise ValueError("Opposite mismatch")
            else:
                _, strict, _, pair, a, z, n, *_ = earlier[key]
                if (row["any"], row["last_pair"]) != (strict, pair):
                    raise ValueError("Standard mismatch")
            if (a, z, n) != (row["first"], row["last"], row["eligible"]) or not (
                row["simple_call"]
                <= row["call"]
                <= row["call"] + row["rejected_invalid"]
                <= int(a != z)
            ):
                raise ValueError("Earlier flags inconsistent")
            if (
                row["tag_first"] > row["any"]
                or row["tag_last"] > row["any"]
                or row["tag_multiple"] > int(n > 1)
                or row["invalid_plain"] != row["rejected_invalid"] * row["reject_plain"]
                or row["reject_plain"] > int(a != z)
            ):
                raise ValueError("Incorrect label split")
            data[key] = row
    if len(data) != 2496:
        raise ValueError("Incomplete")
    return data


def exact(x, den, k=1):
    """Convolve the integer-valued empirical distributions for four fixed topics."""
    x = np.asarray(x)
    if len(x) not in (48, 96) or x.ndim != 1 or x.dtype.kind != "i" or den < 1 or k < 1:
        raise ValueError("Expected integer problem totals with four equal strata")
    prob = np.ones(1)
    total = 0
    for arr in np.split(x, 4):
        low = int(arr.min())
        base = np.bincount(arr - low) / len(arr)
        total += low * len(arr)
        for _ in arr:
            prob = np.convolve(prob, base)
    cdf = np.cumsum(prob / prob.sum())
    ends = total + np.searchsorted(cdf, [0.025 / k, 1 - 0.025 / k], side="left")
    return 100 * np.array([x.sum(), *ends]) / (len(x) * den)


def summarize(data):
    groups = []
    estimates = []
    for panel, n in PANELS.items():
        b = 1 if panel == "transfer" else 2
        cells = product(V, range(n), range(2), range(b))
        x = [data[panel, *k] for k in cells]
        z = {k: np.array([r[k] for r in x]).reshape(2, n, 2, b) for k in NAMES}
        first, last = z["first"], z["last"]
        for spec in ("both", "1", "2"):
            where = slice(None) if spec == "both" else slice(int(spec) - 1, int(spec))
            for j, v in enumerate(V):
                a = {k: v0[j, :, where, :] for k, v0 in z.items()}
                f, lst, c = a["first"], a["last"], a["eligible"]
                totals = [int(a[k].sum()) for k in NAMES[1:]]
                split = [
                    (c == 0).sum(),
                    (c == 1).sum(),
                    (c > 1).sum(),
                    ((c == 0) & (a["capped"] == 1)).sum(),
                    ((c == 0) & (a["refused"] == 1)).sum(),
                    f[c == 1].sum(),
                    f[c > 1].sum(),
                    lst[c > 1].sum(),
                    (f > lst).sum(),
                    (f < lst).sum(),
                ]
                groups.append([panel, spec, v, f.size, *totals, *split])
        delta = first - last
        targets = {
            name: arr[0] - arr[1]
            for name, arr in (
                ("first_gap", first),
                ("last_gap", last),
                ("H", delta),
                ("cad_first", z["cad_first"]),
                ("last_pair", z["last_pair"]),
                ("tag_first", z["tag_first"]),
                ("tag_last", z["tag_last"]),
                ("tag_H", z["tag_first"] - z["tag_last"]),
                ("external_difference", z["cad_first"] - z["last_pair"]),
            )
        }
        for k, arr in targets.items():
            block = arr.sum(2)
            parts = {
                "both": (block.sum(1), 2 * b),
                "1": (block[:, 0], b),
                "2": (block[:, 1], b),
                "2_minus_1": (block[:, 1] - block[:, 0], b),
            }
            for tag, (stat, den) in parts.items():
                for mult in (
                    (1, 3, 63)
                    if panel == "opposite" and tag == "both" and k in stress.LABELS
                    else (1,)
                ):
                    q = exact(stat, den, mult)
                    estimates.append(
                        [
                            panel,
                            tag,
                            k,
                            mult,
                            *fmt(q),
                            int((stat > 0).sum()),
                            int((stat < 0).sum()),
                            n,
                        ]
                    )
        both = (targets["first_gap"].sum((1, 2)) > 0) & (targets["last_gap"].sum((1, 2)) < 0)
        estimates.append(
            [panel, "both", "both_signs", 1, *fmt(exact(both.astype(int), 1)), both.sum(), 0, n]
        )
    return groups, estimates


def check(out=d.OUT, write=False):
    counts, tests = summarize(read(out))
    cols = (
        "zero",
        "single",
        "multiple",
        "empty_cap",
        "empty_refused",
        "single_pass",
        "multi_first",
        "multi_last",
        "first_only",
        "last_only",
    )
    calibrate.save_csv(
        out / "scope_counts.csv", ("panel", "spec", "model", "n", *NAMES[1:], *cols), counts, write
    )
    calibrate.save_csv(
        out / "scope_intervals.csv",
        ("panel", "spec", "measure", "k", "mean", "low", "high", "positive", "negative", "n"),
        tests,
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Parse existing private responses locally")
    args = p.parse_args()
    if args.export:
        export(d.OUT)
    check(write=args.export)
    print("Verified 2,496 block audits and discrete sensitivity analysis.")
