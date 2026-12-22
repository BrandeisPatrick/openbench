"""Recompute the locked replication from text-free release statistics."""

import argparse
import csv
import gzip
import json
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from . import aggregate as ag
from . import design as d
from . import run
from .design import core

PRIMARY = (*d.BASELINES, "norm80")
COMPARISONS = (
    *((m, k) for m in d.STUDENTS for k in d.BASELINES),
    ("label80", "norm80"),
    ("label160", "norm160"),
    ("label160", "label80"),
    ("norm160", "norm80"),
    ("mean", "base"),
    ("sum", "base"),
    ("sum", "mean"),
)
EPS = 1e-6  # in points
NAMES = (
    "rewrite",
    "adjusted",
    "all_tasks",
    "concentration",
    "solve",
    "program",
    "instruction",
    "others",
    "prefix",
    "literal",
    "shape",
    "block0",
    "block1",
    "q2",
    "q4",
    "q9",
)


def verify(root):
    audit = json.loads((root / ag.META).read_text())
    if audit["plan"] != core.digest(d.plan()) or audit["n"] != d.count():
        raise ValueError("Wrong plan")
    if audit["files"] != {f: core.file_hash(root / f) for f in ag.FILES}:
        raise ValueError("Data changed")
    if set(audit["members"]) != set(d.MEMBERS):
        raise ValueError("Missing models")
    for m, info in audit["members"].items():
        run.meta(m, info)
    run.consistent(audit["members"])
    seen = {(p, m, t) for p in d.PANELS for m in d.MEMBERS for t in d.TEACHERS}
    tt = {}
    with (root / ag.COUNTS).open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(ag.FIELDS):
            raise ValueError("Wrong usage header")
        for p, m, t, *vals in reader:
            if (p, m, t) not in seen:
                raise ValueError("Bad usage row")
            seen.remove((p, m, t))
            n, e, s, c, ni, no = map(int, vals)
            if not (
                n == len(d.prompts(p)) // 3
                and 0 <= e <= s <= n
                and 0 <= c <= n
                and n <= ni <= n * (2048 - d.LIMIT)
                and n + c * (d.LIMIT - 1) <= no <= n * d.LIMIT
            ):
                raise ValueError("Broken count")
            if tt.setdefault((p, t), ni) != ni:
                raise ValueError("Different input length")
    if seen:
        raise ValueError("Incomplete diagnostics")


def read_table(rows, header, members, nf):
    source = {
        (p, m): np.full((d.N[p], d.FORMS[p], 3, nf), np.nan) for p in d.PANELS for m in members
    }
    if next(rows) != header:
        raise ValueError("Unexpected columns")
    for p, m, i, j, task, *vals in rows:
        if not (len(vals) == nf and 0 <= int(i) < d.N[p] and 0 <= int(j) < d.FORMS[p]):
            raise ValueError("Invalid case")
        slot = source[p, m][int(i), int(j), d.TEACHERS.index(task)]
        if not np.isnan(slot).all():
            raise ValueError("Duplicate case")
        slot[:] = np.array(vals, dtype=float)
        if not np.all(np.abs(slot) <= 1) or (nf == 30 and slot[:28].min() < 0):
            raise ValueError("Invalid statistic")
    if not all(np.isfinite(t).all() for t in source.values()):
        raise ValueError("Missing row")
    return source


def load(root):
    verify(root)
    candidates = [g + "_" + m for g in d.SIZES for m in ag.CANDIDATES]
    with gzip.open(root / ag.DATA, "rt", encoding="utf-8", newline="") as file:
        data = read_table(csv.reader(file), ag.HEADER, candidates, 30)
    with (root / ag.ASSAY).open(newline="") as file:
        check = read_table(csv.reader(file), list(ag.TEST), d.SIZES, 2)
    return data, check


@cache
def weights(n):
    if n not in d.N.values():
        raise ValueError("Bad number of situations")
    width = n // 4
    ranges = np.arange(4)[None, :, None] * width
    idx = np.random.default_rng(d.SEED + n).integers(width, size=(d.RESAMPLES, 4, width)) + ranges
    tally = np.zeros((d.RESAMPLES, n), dtype=np.int32)
    np.add.at(tally, (np.arange(d.RESAMPLES)[:, None], idx.reshape(d.RESAMPLES, n)), 1)
    return tally / n


def bounds(z):
    if z.shape != (d.RESAMPLES,) or not np.isfinite(z).all():
        raise ValueError("Invalid draws")
    return np.sort(z)[[499, 19499, 124, 19874]]


def stats_by_task(x, size):
    """Keep scenario and instruction axes. Reference dimensions are size, teacher and view."""
    if x.ndim != 4 or x.shape[-2:] != (3, 30):
        raise ValueError("Wrong panel")
    k = x[..., :27].reshape(*x.shape[:3], 3, 3, 3)
    own = k[:, :, :, d.SIZES.index(size)]
    sim = own.mean(-1)
    task = 1.5 * (np.diagonal(sim, axis1=-2, axis2=-1) - sim.mean(-1))
    specific = sim[..., 2] - sim[..., :2].mean(-1)
    interaction = specific[:, :, 2] - specific[:, :, :2].mean(-1)
    self_sim = x[:, :, :, 27]
    consistency = self_sim[:, :, 2] - self_sim[:, :, :2].mean(-1)
    views = own[:, :, 2, 2] - own[:, :, 2, :2].mean(-2)
    alt = k[:, :, 2].mean(-1)
    external = alt[..., 2] - alt[..., :2].mean(-1)
    if not np.allclose(task[:, :, 2], views.mean(-1), rtol=0, atol=1e-11):
        raise ValueError("View mismatch")
    if not np.allclose(task[:, :, 2], external[:, :, d.SIZES.index(size)], rtol=0, atol=1e-11):
        raise ValueError("Wrong reference")
    metrics = np.stack(
        (
            task[:, :, 2],
            interaction,
            task.mean(-1),
            consistency,
            task[:, :, 0],
            task[:, :, 1],
            sim[:, :, 2, 2],
            sim[:, :, 2, :2].mean(-1),
            *np.moveaxis(views, -1, 0),
            x[:, :, 2, 28],
            x[:, :, 2, 29],
            *np.moveaxis(external, -1, 0),
        ),
        axis=-1,
    )
    return metrics * 100


def numeric(row):
    result = {}
    for k, v in row.items():
        if isinstance(v, (np.floating, float)):
            if not np.isfinite(v):
                raise ValueError("Nonfinite " + k)
            v = round(float(v), 8) or 0.0
        if isinstance(v, np.bool_):
            v = bool(v)
        result[k] = v
    return result


def summarize(values, primary=False):
    if values.shape not in [(d.N[p], d.FORMS[p], len(NAMES)) for p in d.PANELS]:
        raise ValueError("Incorrect sample grid")
    n, w, _ = values.shape
    means = values.mean((0, 1))
    row = dict(zip(NAMES, means, strict=True))
    scenario = values.mean(1)
    for k in ("rewrite", "adjusted", "all_tasks", "concentration"):
        y = scenario[:, NAMES.index(k)]
        low, high, adjlow, adjhigh = bounds(weights(n) @ y)
        row[k + "_low"], row[k + "_high"] = low, high
        if k == "rewrite":
            row["primary_low"] = adjlow if primary else ""
            row["primary_high"] = adjhigh if primary else ""
            omitted = (y.sum() - y.reshape(4, -1).sum(axis=1)) / (n * 3 / 4)
            row.update(omit_low=omitted.min(), omit_high=omitted.max())
    words = values[:, :, 0].mean(0)
    for i in range(4):
        row["form" + str(i)] = words[i] if i < w else ""
    row.update(
        first="",
        last="",
        title="",
        two_sentences="",
        placement="",
        placement_low="",
        placement_high="",
    )
    if w == 4:
        delta = values[:, 0::2, 0].mean(1) - values[:, 1::2, 0].mean(1)
        low, high, _, _ = bounds(weights(n) @ delta)
        row.update(
            first=words[0::2].mean(),
            last=words[1::2].mean(),
            title=words[:2].mean(),
            two_sentences=words[2:].mean(),
            placement=delta.mean(),
            placement_low=low,
            placement_high=high,
        )
    return row


def gate(summary, other_sizes, eligible):
    if len(other_sizes) != 3 or summary["primary_low"] == "":
        raise ValueError("Primary estimate missing")
    signs = (
        *other_sizes,
        summary["block0"],
        summary["block1"],
        *(summary[f"form{i}"] for i in range(4)),
    )
    return bool(eligible and min(signs) > EPS and summary["primary_low"] > EPS)


def teacher_controls(check):
    rows = []
    eligible = True
    for p in d.PANELS:
        for size in d.SIZES:
            v = check[p, size][:, :, 2, :] * 100
            gap = (v[:, :, 0] - v[:, :, 1]).mean(1)
            lo, hi, _, _ = bounds(weights(d.N[p]) @ gap)
            if p == "new" and lo <= EPS:
                eligible = False
            rows.append(
                numeric(
                    dict(
                        panel=p,
                        size=size,
                        routed=v[:, :, 0].mean(),
                        uniform=v[:, :, 1].mean(),
                        advantage=gap.mean(),
                        low=lo,
                        high=hi,
                        distinct=lo > EPS,
                    )
                )
            )
    return rows, eligible


def compute(data, check):
    teachers, eligible = teacher_controls(check)
    levels, comparisons = [], []
    calls = {}
    rank = True
    for panel in d.PANELS:
        by_model = {
            (g, m): stats_by_task(data[panel, g + "_" + m], g)
            for g in d.SIZES
            for m in ag.CANDIDATES
        }
        for m in ag.CANDIDATES:
            by_model["pooled", m] = np.mean([by_model[g, m] for g in d.SIZES], axis=0)
        for size in (*d.SIZES, "pooled"):
            for m in ag.CANDIDATES:
                levels.append(
                    numeric(dict(panel=panel, size=size, model=m, **summarize(by_model[size, m])))
                )
        for a, b in COMPARISONS:
            effects = {g: by_model[g, a] - by_model[g, b] for g in (*d.SIZES, "pooled")}
            primary = panel == "new" and a == "label80" and b in PRIMARY
            for g, values in effects.items():
                focus = primary and g == "pooled"
                summary = summarize(values, focus)
                result = ""
                if focus:
                    result = gate(summary, [effects[t][:, :, 0].mean() for t in d.SIZES], eligible)
                    calls[b] = result
                if (
                    primary
                    and g != "pooled"
                    and b in d.BASELINES
                    and (values[:, :, 0].mean(0) <= EPS).any()
                ):
                    rank = False
                comparisons.append(
                    numeric(dict(panel=panel, size=g, left=a, right=b, **summary, passed=result))
                )
    persistence = next(
        x
        for x in comparisons
        if (x["panel"], x["size"], x["left"], x["right"])
        == ("new", "pooled", "label160", "norm160")
    )
    decision = dict(
        teacher_check=eligible,
        comparisons=calls,
        ordering=all(calls[t] for t in d.BASELINES),
        all_cells=rank,
        normalization=calls["norm80"],
        positive_at_160=persistence["rewrite"] > EPS,
    )
    return dict(levels=levels, comparisons=comparisons, teacher_checks=teachers), decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--root", type=Path, default=ag.OUT)
    args = p.parse_args()
    tables, decision = compute(*load(args.root))
    with tempfile.TemporaryDirectory() as dest:
        for key, rows in tables.items():
            with (Path(dest) / (key + ".csv")).open("w", newline="") as out:
                w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        core.write_json(Path(dest) / "decision.json", decision)
        for file in Path(dest).iterdir():
            target = args.root / file.name
            if args.write:
                target.write_bytes(file.read_bytes())
            elif target.read_bytes() != file.read_bytes():
                raise ValueError("Different " + file.name)
    print(
        "Verified",
        d.count(),
        "openings and",
        len(tables["comparisons"]),
        "contrasts.",
        json.dumps(decision, sort_keys=True),
    )


if __name__ == "__main__":
    main()
