"""Validate the fixed reply audit, then resample matched problems within topic."""

import csv
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from typing import NamedTuple

import numpy as np

from experiments.confirm import design as replicate
from experiments.shift import design as initial

from . import answers, checker, regrade
from .collect import encode
from .data import ROOT, pct
from .design import file_hash

FLAGS = ROOT / "opus_flags.csv"
HASH = "1d630c5ac85eb39c3e79dab428f2e78ee02522b80fd8262bf56378eeee13f075"
REPLICATES = 50_000
SEED = 24122682
MEASURES = ("plain", "boxed", "interaction")


class Flags(NamedTuple):
    cap: int
    empty: int
    numeric: int
    passed: int
    plain: int
    boxed: int
    unresolved: int
    used_box: int


def expected():
    for m in initial.MODELS:
        for i, w, d in product(initial.selected(m), range(2), range(2)):
            yield "initial", m, i, w, d
    for m, i, w, d in product(replicate.VERSIONS, range(96), range(2), range(2)):
        yield "matched", m, i, w, d


@cache
def observations():
    if file_hash(FLAGS) != HASH:
        raise ValueError("Changed flag inputs")
    gold = answers.keys()
    entries = {}
    with FLAGS.open(newline="") as f:
        it = csv.reader(f)
        if tuple(next(it)) != regrade.HEADER:
            raise ValueError("Changed header")
        for panel, m, i, w, d, *values in it:
            if set(values) - {"0", "1"}:
                raise ValueError("Expected bits only")
            key = panel, m, int(i), int(w), int(d)
            if key in entries:
                raise ValueError("Duplicate")
            v = Flags(*map(int, values))
            numeric = checker.is_number(gold[panel][int(i)])
            if (v.empty and (v.numeric or v.passed or v.unresolved)) or (
                v.unresolved and (v.numeric or v.passed)
            ):
                raise ValueError("Incompatible resolution flags")
            if v.boxed != (not v.passed and not v.empty) or v.plain != (
                v.boxed and not (numeric and v.numeric)
            ):
                raise ValueError("Incompatible route")
            entries[key] = v
    if set(entries) != set(expected()):
        raise ValueError("Missing or extra rows")
    return entries


def reductions():
    by = defaultdict(Counter)
    twins = defaultdict(Counter)
    data = observations()
    for (panel, m, i, w, d), v in data.items():
        tags = [(panel, m)]
        if m not in initial.OFF:
            tags.extend([(panel, "all"), ("both", "ordinary")])
        if m in ("48", "5") and panel == "initial" and i in initial.selected(m + "d"):
            tags.append((panel, m + "_adaptive_subset"))
        for tag in tags:
            t = by[tag]
            t["n"] += 1
            t.update(v._asdict())
            t["changed"] += v.boxed - v.plain
            t["changed_at_cap"] += v.cap * (v.boxed - v.plain)
            if d:
                continue
            u = data[panel, m, i, w, 1]
            t = twins[tag]
            t["messages"] += 1
            # Eligibility is necessary but not sufficient for an AI to alter a pair decision.
            t["both_fail"] += int(u.passed + v.passed == 0)
            t["both_pass"] += int(u.passed + v.passed == 2)
            t["strict"] += int(u.passed != v.passed)
            t["unresolved"] += int(bool(u.unresolved or v.unresolved))
            for key in ("plain", "boxed"):
                if not (getattr(v, key) or getattr(u, key)):
                    continue
                t[key + "_any"] += 1
                t[key + ("_break" if u.passed == v.passed else "_tie")] += 1

    def encode_by(counts, cols):
        return encode(
            ("panel", "model", *cols),
            [(*tag, *(row[k] for k in cols)) for tag, row in sorted(counts.items())],
        )

    return {
        "routing.csv": encode_by(by, ("n", *Flags._fields, "changed", "changed_at_cap")),
        "opportunity.csv": encode_by(
            twins,
            (
                "messages",
                "strict",
                "both_fail",
                "both_pass",
                "unresolved",
                "plain_any",
                "plain_break",
                "plain_tie",
                "boxed_any",
                "boxed_break",
                "boxed_tie",
            ),
        ),
    }


def paired(panel):
    d = observations()
    for i, w, j in product(range(96), range(2), range(2)):
        yield i, w, j, d[panel, "48", i, w, j], d[panel, "5", i, w, j]


def resample(panel):
    # Counts for all four draws by case, keeping the two release grades matched.
    changes = np.zeros((96, 3), dtype=np.int16)
    for i, _, _, a, b in paired(panel):
        p = b.plain - a.plain
        q = b.boxed - a.boxed
        changes[i] += (p, q, q - p)
    rng = np.random.default_rng(SEED + int(panel == "matched"))
    sim = np.zeros((REPLICATES, 3), dtype=np.int16)
    for offset in range(0, 96, 24):
        for lo in range(0, REPLICATES, 1000):
            idx = offset + rng.integers(24, size=(1000, 24))
            sim[lo : lo + 1000] += changes[idx].sum(axis=1).astype(np.int16)
    # Descriptive, nominal family coverage over six displayed differences only.
    tail = 0.05 / (2 * 2 * len(MEASURES))
    lo, hi = np.quantile(sim, [tail, 1 - tail], axis=0, method="inverted_cdf")
    out = []
    for j, k in enumerate(MEASURES):
        vec = changes[:, j]
        out.append(
            (
                panel,
                k,
                96,
                384,
                int(vec.sum()),
                pct(vec.sum() / 384),
                pct(lo[j] / 384),
                pct(hi[j] / 384),
                int((vec < 0).sum()),
                int((vec == 0).sum()),
                int((vec > 0).sum()),
            )
        )
    return out


def sensitive(panel):
    rows = list(paired(panel))
    caps = {i for i, _, _, a, b in rows if a.cap or b.cap}
    groups = {
        "all": rows,
        "neither_at_cap": [r for r in rows if not (r[3].cap or r[4].cap)],
        "no_cap_on_problem": [r for r in rows if r[0] not in caps],
        "resolved_only": [r for r in rows if not (r[3].unresolved or r[4].unresolved)],
        "first_wording": [r for r in rows if not r[1]],
        "other_wording": [r for r in rows if r[1]],
        "first_draw": [r for r in rows if not r[2]],
        "other_draw": [r for r in rows if r[2]],
        "both_failed": [r for r in rows if not (r[3].passed or r[4].passed)],
    }
    out = []
    for label, v in groups.items():
        n = len(v)
        for mode in ("plain", "boxed"):
            x, y = (sum(getattr(row[j], mode) for row in v) for j in (3, 4))
            # Independent arbitrary assignment of unresolved comparison results.
            a, b = (sum(row[j].unresolved for row in v) for j in (3, 4))
            out.append(
                (
                    panel,
                    label,
                    mode,
                    len({r[0] for r in v}),
                    n,
                    x,
                    y,
                    pct((y - x) / n),
                    pct((y - x - b) / n),
                    pct((y - x + a) / n),
                )
            )
    return out


def reports():
    stats = []
    bounds = []
    for name in ("initial", "matched"):
        stats.extend(resample(name))
        bounds.extend(sensitive(name))
    return {
        "answers.csv": answers.report(),
        **reductions(),
        "contrasts.csv": encode(
            (
                "panel",
                "measure",
                "problems",
                "draws_per_release",
                "delta",
                "pp",
                "low",
                "high",
                "negative_cases",
                "tie_cases",
                "positive_cases",
            ),
            stats,
        ),
        "sensitivity.csv": encode(
            (
                "panel",
                "subset",
                "format",
                "problems",
                "draws_per_release",
                "opus48",
                "opus5",
                "pp",
                "unresolved_low",
                "unresolved_high",
            ),
            bounds,
        ),
    }
