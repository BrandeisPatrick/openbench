"""Offline analysis of a complete panel. The four adjusted comparisons cannot be replaced."""

import argparse
import json

import numpy as np

from experiments.delivery.steps import binary_distance
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, measure

from . import design as d
from . import observations as obs

PRIMARY = ("D", "L", "P", "E")
POSITION = (
    "assigned",
    "before_before",
    "before_after",
    "after_before",
    "after_after",
    "all_positions",
)
FIXED = ((0, 0), (0, 1), (1, 0), (1, 1))
NAMES = ("case_scores.csv", "intervals.csv", "levels.csv", "decision.json")
COLS = (
    "scope",
    "measure",
    "n",
    "mean",
    "low",
    "high",
    "k",
    "omit1",
    "omit2",
    "omit3",
    "omit4",
)
LEVELS = (
    "model",
    "scope",
    "n",
    "early",
    "by256",
    "by512",
    "function",
    "strict",
    "fence_only",
    "cap",
    "refusal",
    "other_missing_pair",
)
READ = (
    "def128",
    "def256",
    "def512",
    "function",
    "closed_function",
    "fence_only",
    "cap",
    "refused",
    "other_missing_pair",
)


def quantity(r, name):
    if name == "other_missing_pair":
        return r["function"] and not r["closed_function"] and not r["fence_pair"]
    return r[name]


def tensor(data):
    """Axes: case, release, wording, position, draw, flag."""
    matrix = np.full((96, 4, 2, 2, 2, len(READ)), np.nan)
    for (v, i, t, s, b, f), r in data.items():
        if t == 1:
            matrix[i, d.VERSIONS.index(v), s, d.layout()[i][s] ^ f, b, :] = [
                quantity(r, n) for n in READ
            ]
    if not np.isfinite(matrix).all():
        raise ValueError("Missing code request")
    return matrix


def paired_metrics(dist, rates):
    """Produce left, middle and right values, then compare the first two."""
    loss = -np.diff(rates, axis=1)
    g = loss[:, :, READ.index("function")]
    h = loss[:, :, READ.index("closed_function")]
    add = loss[:, :, READ.index("fence_only")]
    out = {"D": dist[:, 0] - dist[:, 1], "L": g[:, 1] - g[:, 0], "P": h[:, 1] - g[:, 1]}
    for j, label in enumerate(("earlier", "selected", "later")):
        out["distance_" + label] = dist[:, j]
        out["loss_" + label] = g[:, j]
        out["strict_" + label] = h[:, j]
        for k in ("def128", "def256", "def512"):
            out[k + "_" + label] = loss[:, j, READ.index(k)]
    out["loss_reclosed"] = h[:, 1] + add[:, 1]
    out["fence_contribution"] = -add[:, 1]
    out["loss_excess"] = g[:, 1] - (g[:, 0] + g[:, 2]) / 2
    out["distance_excess"] = dist[:, 1] - (dist[:, 0] + dist[:, 2]) / 2
    return out


def assemble(data, vectors):
    flags = tensor(data)
    scores = {}
    totals = []
    groups = np.array([row[:2] for row in d.layout()])
    choice = np.arange(96)
    cube = {w: np.stack([vectors[i, w] for i in choice]) for w in obs.WIDTHS}

    def dist(w, pos):
        x = cube[w][:, 3:].reshape(96, 2, 2, 3)
        if pos is None:
            return x.mean(axis=(1, 2))
        return (x[choice, 0, pos[:, 0]] + x[choice, 1, pos[:, 1]]) / 2

    for scope, pos in zip(
        POSITION, [groups, *[np.tile(x, (96, 1)) for x in FIXED], None], strict=True
    ):
        codes = (
            flags.reshape(96, 4, 4, 2, -1)
            if pos is None
            else np.stack([flags[choice, :, s, pos[:, s], :, :] for s in (0, 1)], axis=2)
        )
        values = 100 * codes.mean(axis=(2, 3))
        sub = paired_metrics(dist(128, pos), values)
        for p, v in enumerate(d.VERSIONS):
            total = codes[:, p].sum(axis=(0, 1, 2)).astype(int)
            totals.append([v, scope, 96 * codes.shape[2] * 2, *total])
        if scope == "assigned":
            for key in ("def128", "function", "closed_function"):
                x = codes[:, :, :, :, READ.index(key)]
                q = binary_distance(x[:, :3], x[:, 1:]).mean(2)
                for j in range(3):
                    sub[f"binary_{key}_{j}"] = q[:, j]
            for w in obs.WIDTHS:
                arr = cube[w][:, :3]
                label = scope if w == 128 else f"width{w}"
                scores[label] = {
                    "E": arr[:, 1] - (arr[:, 0] + arr[:, 2]) / 2,
                    "J_earlier": arr[:, 0],
                    "J_selected": arr[:, 1],
                    "J_later": arr[:, 2],
                }
                if w != 128:
                    a = dist(w, pos)
                    scores[label]["D"] = a[:, 0] - a[:, 1]
        scores.setdefault(scope, {}).update(sub)
    for key in ("D", "L", "P", "loss_selected", "strict_selected"):
        scores.setdefault("order_difference", {})[key] = (
            scores["before_after"][key] - scores["after_before"][key]
        )
    return scores, totals, groups


def report(data, vectors, cost):
    scores, levels, groups = assemble(data, vectors)
    allrows = []
    intervals = []
    estimates = {}
    w = {n: measure.weights(n) for n in (24, 96)}

    def summarize(scope, results, indices, k):
        arr = np.column_stack([v[indices] for v in results.values()])
        triples = measure.bootstrap(arr, w[len(indices)], k)
        omitted = measure.omitted(arr)
        for col, (key, t) in enumerate(zip(results, triples, strict=True)):
            intervals.append([scope, key, len(indices), *fmt(t), k, *fmt(omitted[:, col])])
            estimates[scope, key] = t

    for scope, items in scores.items():
        for name, a in items.items():
            for i, x in enumerate(fmt(a)):
                allrows.append([scope, i, name, x])
        if scope == "assigned":
            summarize(scope, {key: items[key] for key in PRIMARY}, np.arange(96), len(PRIMARY))
            for j, p in enumerate(FIXED):
                ids = np.where((groups == p).all(axis=1))[0]
                if len(ids) != 24 or any(np.sum(ids // 24 == t) != 6 for t in range(4)):
                    raise ValueError("Wrong placement strata")
                summarize(
                    "subset_" + POSITION[j + 1],
                    {key: items[key] for key in PRIMARY},
                    ids,
                    1,
                )
        extra = {key: a for key, a in items.items() if scope != "assigned" or key not in PRIMARY}
        summarize(scope, extra, np.arange(96), 1)
    adjudicate = {
        k: bool(estimates["assigned", k][2] < 0 if k == "E" else estimates["assigned", k][1] > 0)
        for k in PRIMARY
    }
    summary = {
        "n": len(data),
        "cost_usd": cost,
        "primary": {k: list(map(float, fmt(estimates["assigned", k]))) for k in PRIMARY},
        "checks": adjudicate,
        "reversal": adjudicate["D"] and adjudicate["L"],
        "parser": adjudicate["P"],
        "negative_excess": adjudicate["E"],
        "usage": {},
    }
    for m in d.VERSIONS:
        cells = [r for key, r in data.items() if key[0] == m]
        summary["usage"][m] = {
            "n": len(cells),
            "input": sum(x["input"] for x in cells),
            "output": sum(x["output"] for x in cells),
            "refused": sum(x["stop"] == "refusal" for x in cells),
            "capped": sum(x["stop"] == "max_tokens" for x in cells),
            "empty": sum(x["chars"] == 0 for x in cells),
        }
    return allrows, intervals, levels, summary


def check(out=d.OUT, write=False):
    cases, intervals, levels, summary = report(*obs.read(out))
    calibrate.save_csv(out / NAMES[0], ("scope", "case", "measure", "value"), cases, write)
    calibrate.save_csv(out / NAMES[1], COLS, intervals, write)
    calibrate.save_csv(out / NAMES[2], LEVELS, levels, write)
    calibrate.save_json(out / NAMES[3], summary, write)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export",
        action="store_true",
        help="Rebuild tables from the complete private panel",
    )
    args = p.parse_args()
    if args.export:
        obs.export()
    print(json.dumps(check(write=args.export), sort_keys=True))
