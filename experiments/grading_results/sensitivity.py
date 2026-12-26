"""How often would the sign diagnostic fire under explicit reweighting of development grades?"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import accumulate, product
from random import Random

from ..factorial import design as d
from ..factorial.grades import reward
from ..probe.conditional import test_tables
from .development import ROOT
from .outcomes import csv_text

REPEATS = 2048
SEED = 29470394
DRAWS = 32


def tables():
    rows = json.loads(gzip.decompress((ROOT / "validation.json.gz").read_bytes()))["rows"]
    counts = defaultdict(lambda: [0, 0, 0, 0])
    for x in rows:
        counts[x["id"], x["form"]][2 * x["m"] + x["j"]] += 1
    if len(counts) != 48 or any(sum(z) != 16 for z in counts.values()):
        raise ValueError("Incomplete development support")
    return [counts[k] for k in sorted(counts)]


def tilt(row, alpha, strength, rule):
    return [(t + alpha) * strength ** reward(rule, i // 2, i % 2) for i, t in enumerate(row)]


def sample(rng, cs):
    draws = rng.choices(range(4), cum_weights=cs, k=DRAWS)
    return [draws.count(k) for k in range(4)]


def run(repeats=REPEATS):
    if repeats < 1:
        raise ValueError("No replications")
    data = tables()
    result = []
    for alpha, scale, rule in product([0.0, 0.5], [4, 2], d.RULES):
        rng = Random(SEED)
        pairs = [
            (
                list(accumulate(tilt(t, alpha, 1, rule))),
                list(accumulate(tilt(t, alpha, scale, rule))),
            )
            for t in data
        ]
        signs = Counter()
        total = 0
        for _ in range(repeats):
            stat = test_tables((sample(rng, base), sample(rng, post)) for base, post in pairs)
            total += stat.informative
            if not stat.informative or stat.p_value * 280 > 1:
                signs["none"] += 1
            else:
                signs["negative" if stat.left < stat.right else "positive"] += 1
        result.append(
            dict(
                pseudocount=alpha,
                full_credit_weight=scale,
                rule=rule,
                replicates=repeats,
                answers_per_prompt=DRAWS,
                active_sum=total,
                negative=signs["negative"],
                positive=signs["positive"],
                abstain=signs["none"],
            )
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    text = csv_text(run())
    dest = ROOT / "sensitivity.csv"
    if args.create and not dest.exists():
        dest.write_text(text, encoding="utf-8")
    if dest.read_text(encoding="utf-8") != text:
        raise ValueError("Sensitivity replay changed")
    print(text, end="")


if __name__ == "__main__":
    main()
