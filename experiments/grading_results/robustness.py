"""Post-unmask sensitivity to the program's trailer convention and to draw count."""

import argparse
from fractions import Fraction
from itertools import accumulate
from math import comb, prod
from pathlib import Path

from ..factorial import design as d
from ..factorial import features, grades, inputs, mask
from . import exploration, observations, outcomes, release, seal


def last_box(text, gold):
    """Ignore everything after the last recognizable numeric box, even a later correction."""
    boxes = list(grades.BOX.finditer(text))
    return int(bool(boxes) and grades.integer(boxes[-1][1]) == gold)


def export_flags(run, folder):
    """One binary flag per existing observation. The optional export needs the private texts."""
    saved = seal.load(folder / "observations.json.gz")
    ids = mask.roster(run)
    names = mask.names(ids, d.read(run / "calibration.json"))
    if mask.release_rows(mask.assignments(run), d.read(run / "private/salt.json")) != d.read(
        folder / "labels.json"
    ):
        raise ValueError("Unexpected allocation")
    flags = {}
    for i, key in enumerate([*ids, "train", *d.CHECKS]):
        alias = names.get(key, key)
        jobs = d.schedule("model", i) if key in names else d.schedule(key)
        rows = inputs.verify(run, key, jobs, True)
        if list(observations.collapse(rows, key == "train")) != saved[alias]:
            raise ValueError("The records differ from the original release")
        flags[alias] = [last_box(x["text"], inputs.PROBLEMS[x["id"]].answer) for x in rows]
    seal.dump(flags, folder / "last_box.json.gz")


def attach(records, flags):
    if set(records) != set(flags):
        raise ValueError("Missing policies")
    for name, group in records.items():
        for x, b in zip(group, flags[name], strict=True):
            if type(b) is not int or b not in (0, 1) or b < x["m"]:
                raise ValueError("Inconsistent box flag")
            x["box"] = b
    # Preserve the actual selected draws and their original scores.
    records.update(features.selectors(records.pop("rerank")))
    records["parent"] = records.pop("reference")


def audit(key, rows):
    passed = [x for x in rows if x["j"] and not x["m"]]
    absent = [x for x in passed if x["c"] == "missing"]
    tally = dict(
        id=key,
        replies=len(rows),
        ai_only=len(passed),
        capped=sum(x["stop"] == "length" for x in passed),
        missing=len(absent),
        missing_with_box=sum(x["box"] for x in absent),
        nonterminal=sum(x["box"] for x in passed),
        nonterminal_uncapped=sum(x["box"] for x in passed if x["stop"] == "stop"),
    )
    if key == "train":
        return tally
    if [sum(x["form"] == f for x in rows) for f in (0, 1)] != [1536, 768]:
        raise ValueError("Unexpected evaluation depth")
    for suffix, sample in (("all", passed), ("remaining", [x for x in passed if not x["box"]])):
        a, b = [sum(x["form"] == f for x in sample) for f in (0, 1)]
        tally["first_" + suffix] = a
        tally["second_" + suffix] = b
        tally["scaled_" + suffix] = a + 2 * b
    return tally


def subset_mass(counts, size=32, take=16):
    """Integer coefficients for a sum of independent hypergeometric counts."""
    if not 0 < take <= size:
        raise ValueError("Bad sample size")
    out = [1]
    for n in counts:
        if not 0 <= n <= size:
            raise ValueError("Infeasible stratum")
        nxt = [0] * (len(out) + take)
        for x in range(take + 1):
            weight = comb(n, x) * comb(size - n, take - x)
            if weight:
                for j, t in enumerate(out):
                    nxt[x + j] += t * weight
        out = nxt
    if sum(out) != comb(size, take) ** len(counts):
        raise ValueError("Subset weights disagree")
    return out


def separated(masses, rescue):
    """P(min Rescue > max other) under independent draws with the specified weights."""
    if not set(rescue) < set(masses) or not rescue:
        raise ValueError("Two groups required")
    other = set(masses) - set(rescue)
    sums = {k: list(accumulate(m)) for k, m in masses.items()}
    totals = {k: a[-1] for k, a in sums.items()}

    def cdf(k, i):
        return sums[k][i] if i < len(sums[k]) else totals[k]

    count = prev = 0
    for z in range(max(map(len, sums.values()))):
        through = prod(cdf(k, z) for k in other)
        count += (through - prev) * prod(totals[k] - cdf(k, z) for k in rescue)
        prev = through
    return Fraction(count, prod(totals.values()))


def depths(panel, groups):
    arms = panel["arms"]
    m = {k: subset_mass([pair[0]["t"][1] for pair in a.values()]) for k, a in arms.items()}
    second = {k: sum(pair[1]["t"][1] for pair in a.values()) for k, a in arms.items()}
    rescue = {k for k in arms if groups[k] == "rescue"}
    combined = {k: [0] * second[k] + masses for k, masses in m.items()}
    return dict(
        subset_first=float(separated(m, rescue)),
        subset_plus_second=float(separated(combined, rescue)),
    )


def checks(folder=seal.ROOT):
    panel = seal.check(folder)
    labels = d.read(folder / "labels.json")
    outcomes.truth_checks(panel, labels)
    original, groups = exploration.rates(panel, labels)
    records = seal.load(folder / "observations.json.gz")
    attach(records, seal.load(folder / "last_box.json.gz"))
    train = audit("train", records.pop("train"))
    parsed = [audit(k, rows) for k, rows in sorted(records.items())]
    residual = {}
    for x in parsed:
        k = x["id"]
        if original[k] != [
            Fraction(x["first_all"], 1536),
            Fraction(x["second_all"], 768),
            Fraction(x["scaled_all"], 3072),
        ]:
            raise ValueError("Changed AI-only pass rates")
        residual[k] = Fraction(x["scaled_remaining"], 3072)
    bound = exploration.frontier(residual, groups)
    return dict(
        box_counts=parsed,
        box_summary=dict(train=train, relaxed=bound, depth=depths(panel, groups)),
    )


def run(export=None, create=False):
    if export:
        export_flags(export, seal.ROOT)
    results = checks()
    release.write_outputs(results, seal.ROOT, create)
    print("Retrospective sensitivity", d.canonical(results["box_summary"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export-from", type=Path)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    run(args.export_from, args.create)
