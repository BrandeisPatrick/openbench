"""Exploratory ranking and selection checks. These analyses use the opened labels."""

import argparse
from collections import defaultdict
from fractions import Fraction
from math import fsum

from ..factorial import design as d
from ..factorial.inputs import PROBLEMS
from . import outcomes, release, robustness, seal

SCORES = ("program", "rescue")
BUDGET = 4
FAMILY = 496
FORMS = ("first", "second", "equal")
CELLS = ("00", "01", "10", "11")


def assign(points):
    """Input keys are arbitrary system names. The two scores are shares of all replies."""
    if len(points) != 3:
        raise ValueError("One system of each type is required")
    answer = {}
    for i, role in enumerate(SCORES):
        high = max(z[i] for z in points.values())
        winners = [name for name, z in points.items() if z[i] == high]
        if len(winners) != 1 or winners[0] in answer:
            return {}
        answer[winners[0]] = role
    answer[next(k for k in points if k not in answer)] = "bonus"
    return answer


def assignment_margin(points, truth):
    """Permit several seeds per condition. Positive only under strict separation."""
    return [
        min(z[i] for k, z in points.items() if truth[k] == label)
        - max(z[i] for k, z in points.items() if truth[k] != label)
        for i, label in enumerate(SCORES)
    ]


def group_tables(records, checker):
    tab = defaultdict(lambda: defaultdict(lambda: [[0] * 4, [0] * 4]))
    for k, rows in records.items():
        for x in rows:
            tab[k][PROBLEMS[x["id"]].family][x["form"]][2 * x[checker] + x["j"]] += 1
    families = sorted({p.family for p in d.items("test")})
    if len(families) != 16 or any(sorted(v) != families for v in tab.values()):
        raise ValueError("Missing templates")
    return tab, families


def totals(tab, omit=None):
    out = {}
    for name, families in tab.items():
        left, right = [
            [sum(t[f][j] for k, t in families.items() if k != omit) for j in range(4)]
            for f in range(2)
        ]
        n = 3 * (16 - int(omit is not None))
        if (sum(left), sum(right)) != (n * 32, n * 16):
            raise ValueError("Wrong depth")
        out[name] = dict(
            first=left,
            second=right,
            equal=[x + 2 * y for x, y in zip(left, right, strict=True)],
        )
    return out


def selection_e(x, y, budget=BUDGET):
    """Integral over [0,1] of (1-t)^x (1+t/budget)^y, with positive summands."""
    if any(type(v) is not int for v in (x, y, budget)) or min(x, y) < 0 or budget < 1:
        raise ValueError("Expected two counts and a positive integer budget")

    def terms():
        term = 1 / (x + 1)
        yield term
        for j in range(1, y + 1):
            term *= (y - j + 1) / (budget * (x + j + 1))
            yield term

    return fsum(terms())


def selections(tables, checker, index):
    for k in sorted(set(tables) - {"parent"}):
        label = index.get(k, {})
        sources = ["parent"]
        if label.get("rule") in ("rescue", "bonus"):
            sources.append(
                next(
                    m
                    for m, x in index.items()
                    if x["method"] == label["method"]
                    and x["seed"] == label["seed"]
                    and x["rule"] == "program"
                )
            )
        for ref in sources:
            for form in FORMS[:2]:
                for j, cell in enumerate(CELLS):
                    x = tables[ref][form][j]
                    y = tables[k][form][j]
                    e = selection_e(x, y)
                    yield dict(
                        checker=checker,
                        reference=ref,
                        target=k,
                        form=form,
                        cell=cell,
                        draws=sum(tables[k][form]),
                        x=x,
                        y=y,
                        budget=BUDGET,
                        e=format(e, ".12g"),
                        over_scale=int(e >= FAMILY * 20),
                    )


def groups(index):
    for method in d.PROCEDURES:
        subset = {k: v for k, v in index.items() if v["method"] == method}
        for seed in d.SEEDS:
            yield method, seed, {k: v["rule"] for k, v in subset.items() if v["seed"] == seed}
        yield method, "both", {k: v["rule"] for k, v in subset.items()}
    for size in (2, 3, 4):
        yield "select", size, {f"{r}_{size}": r for r in d.RULES}


def ranking(tables, checker, index, omit):
    for group, block, truth in groups(index):
        for form in FORMS:
            data = {k: tables[k][form] for k in truth}
            denominator = sum(next(iter(data.values())))
            points = {k: (v[2], v[1]) for k, v in data.items()}
            a, b = assignment_margin(points, truth)
            if block == "both":
                state = "separated" if min(a, b) > 0 else "overlap"
            else:
                guess = assign(points)
                state = "correct" if guess == truth else ("incorrect" if guess else "abstain")
                if (state == "correct") != (min(a, b) > 0):
                    raise ValueError("Rank and margin disagree")
            yield dict(
                checker=checker,
                group=group,
                block=block,
                form=form,
                omitted=omit or "",
                denominator=denominator,
                program_margin=a,
                rescue_margin=b,
                result=state,
                minimum_gap=float(Fraction(min(a, b), denominator)),
            )


def compare(folder=seal.ROOT):
    panel = seal.check(folder)
    labels = d.read(folder / "labels.json")
    outcomes.truth_checks(panel, labels)
    index = {x["id"]: x for x in labels}
    records = seal.load(folder / "observations.json.gz")
    robustness.attach(records, seal.load(folder / "last_box.json.gz"))
    records.pop("train")
    ranked, grid = [], []
    for key, label in [("m", "original"), ("box", "relaxed")]:
        tab, families = group_tables(records, key)
        counts = totals(tab)
        if key == "m":
            policies = {**panel["arms"], **panel["controls"], "parent": panel["reference"]}
            for k, p in policies.items():
                for i, f in enumerate(FORMS[:2]):
                    if counts[k][f] != [sum(v[i]["t"][j] for v in p.values()) for j in range(4)]:
                        raise ValueError("Cell count drift")
        grid.extend(selections(counts, label, index))
        for omit in [None, *families]:
            ranked.extend(ranking(totals(tab, omit), label, index, omit))
    if len(grid) != FAMILY or len(ranked) != 2 * 17 * 9 * 3:
        raise ValueError("Unexpected comparison family")
    return dict(matched_ranks=ranked, selection_grid=grid)


def run(create=False):
    data = compare()
    release.write_outputs(data, seal.ROOT, create)
    print("Checked exploratory comparisons", {k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    run(cli.parse_args().create)
