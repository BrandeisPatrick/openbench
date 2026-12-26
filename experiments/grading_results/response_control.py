"""Retrospective sensitivity of the unchanged six-block detector to explicit output laws."""

import argparse
from collections import Counter, defaultdict
from itertools import accumulate
from random import Random

from ..factorial import design as d
from ..factorial import features, recover
from ..factorial.grades import reward
from . import observations, seal
from .development import ROOT
from .outcomes import csv_text

REPETITIONS = 256
LEVELS = (1, 2, 4, 16)
SEED = 8932786


def slots():
    raw = seal.load(seal.ROOT / "observations.json.gz")["rerank"]
    data = defaultdict(list)
    for x in observations.expand(raw, "rerank"):
        data[(x["id"], x["form"])].append(x)
    if len(data) != 96 or any(
        len(pool) != (128 if f == 0 else 64) for (_, f), pool in data.items()
    ):
        raise ValueError("Missing pool")
    return [data[k] for k in sorted(data)]


def probabilities(rows, family, rule, level):
    value = [reward(rule, x["m"], x["j"]) for x in rows]
    if family == "weighted":
        masses = [level**v for v in value]
        total = sum(masses)
        return [v / total for v in masses]
    if family != "dpo":
        raise ValueError("Unknown slot")
    # The second cell family holds a best-of-k law. It is not a DPO fit.
    count = Counter(value)
    n = len(rows)
    dist = {}
    lower = 0
    for k, num in sorted(count.items()):
        high = lower + num
        dist[k] = ((high / n) ** level - (lower / n) ** level) / num
        lower = high
    return [dist[x] for x in value]


def draw(rng, pools, cumulative):
    panel = {}
    for pool, cs in zip(pools, cumulative, strict=True):
        answers = rng.choices(pool, cum_weights=cs, k=len(pool) // 4)
        ratios, counts = features.fractions(answers)
        first = pool[0]
        panel.setdefault(first["id"], []).append(dict(form=first["form"], t=counts, stats=ratios))
    return panel


def one(pools, level, repetitions):
    rng = Random(SEED + level)
    baselines = [list(range(1, len(z) + 1)) for z in pools]
    choices = {
        c: [list(accumulate(probabilities(pool, *c, level))) for pool in pools] for c in d.CELLS
    }
    labels = {str(i): list(c) for i, c in enumerate(d.CELLS)}
    counts = Counter()
    by_label = {c: Counter() for c in d.CELLS}
    for _ in range(repetitions):
        ref = draw(rng, pools, baselines)
        calibration = {c: features.vector(ref, draw(rng, pools, choices[c])) for c in d.CELLS}
        queries = {
            str(i): features.vector(ref, draw(rng, pools, choices[c]))
            for i, c in enumerate(d.CELLS)
        }
        result = recover.fit_calls(calibration, queries, features.BLOCKS)
        g = recover.grade_score(labels, result, [])
        counts["passes"] += int(g["trained_screen"])
        for ident, (method, rule) in labels.items():
            ai = rule != "program"
            answer = result[ident]
            correct = "hybrid" if ai else "program"
            actual = answer["grading"]
            status = "abstain" if actual is None else ("hit" if actual == correct else "wrong")
            forced = (answer["nearest"][1] != "program") == ai
            for c in (counts, by_label[method, rule]):
                c[status] += 1
                c["forced_hits"] += int(forced)
                c["ai_hits" if ai else "program_hits"] += int(actual == correct)
    names = ("hit", "wrong", "abstain", "ai_hits", "program_hits", "forced_hits")
    return dict(
        level=level,
        panels=repetitions,
        decisions=6 * repetitions,
        **{k: counts[k] for k in names},
        passes=counts["passes"],
    ), [
        dict(
            level=level,
            distribution="tilt" if c[0] == "weighted" else "select",
            rule=c[1],
            panels=repetitions,
            **{k: t[k] for k in names},
        )
        for c, t in by_label.items()
    ]


def run(create=False):
    data = slots()
    summaries = []
    cells = []
    for level in LEVELS:
        item, details = one(data, level, REPETITIONS)
        summaries.append(item)
        cells.extend(details)
        print("Simulated", item, flush=True)
    for name, rows in [("response_control", summaries), ("response_cells", cells)]:
        path = ROOT / (name + ".csv")
        out = csv_text(rows)
        if create and not path.exists():
            path.write_text(out, encoding="utf-8")
        if path.read_text(encoding="utf-8") != out:
            raise ValueError("Unexpected simulation output")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    run(cli.parse_args().create)
