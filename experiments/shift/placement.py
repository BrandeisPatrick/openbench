"""Post hoc placement checks and decomposition of the coding-only opening contrast."""

import argparse
import json
from itertools import product

import numpy as np

from experiments.delivery import assess
from experiments.delivery import design as code
from experiments.delivery.heldout import by_item
from experiments.replication.aggregate import fmt

from . import calibrate, design, measure, release

FILE = "placement.csv"
HEADER = ("spec1", "spec2", "n", "measure", "mean", "low", "high")


def contrasts(scores, loss):
    """Preserve one observation per problem for every aligned contrast."""

    def column(k):
        return np.array([q[k] for q in scores])

    a, b, c = (column("mmd_code_" + edge) for edge in ("47_48", "48_5", "5_55"))
    # In the difference of the two adjacent MMD estimates, repetition at 4.8 cancels.
    within = (column("a_code_47") - column("a_code_5")) / 2
    return {
        "task_excess": column("excess"),
        "code_47_48": a,
        "code_48_5": b,
        "code_5_55": c,
        "code_excess": b - (a + c) / 2,
        "earlier_minus_selected": a - b,
        "within_term": within,
        "cross_term": a - b - within,
        "extraction_loss": loss,
    }


def groups(layout):
    if len(layout) != 96:
        raise ValueError("Expected all 96 assignments")
    yield "all", "all", list(range(96))
    for one, two in product((0, 1), (2, 3)):
        cases = [i for i, (s, t, *_) in enumerate(layout) if (s, t) == (one, two)]
        if [sum(i // 24 == topic for i in cases) for topic in range(4)] != [6] * 4:
            raise ValueError("Placement group is not balanced within topics")
        yield ("before", "after")[one], ("before", "after")[two - 2], cases


def results():
    plan = json.loads((design.OUT / "opus_inputs.json").read_text())["batch_plan"]
    if plan["layout"] != [list(entry) for entry in design.layout()]:
        raise ValueError("Prompt order changed")
    scores = release.load_items(design.OUT / release.NAMES[1])[release.MAIN]
    parsed = assess.load(assess.A, code.OUT)
    loss = 100 * by_item(parsed, "function", "48", "5")
    table = contrasts(scores, loss)
    matrix = np.column_stack(list(table.values()))
    weights = {n: measure.weights(n) for n in (96, 24)}
    for one, two, ids in groups(plan["layout"]):
        n = len(ids)
        estimates = measure.bootstrap(matrix[ids], weights[n])
        for label, estimate in zip(table, estimates, strict=True):
            yield [one, two, n, label, *fmt(estimate)]


def check(write=False):
    calibrate.save_csv(design.OUT / FILE, HEADER, results(), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild the placement table offline")
    check(parser.parse_args().write)
    print("Verified opening and extraction contrasts by instruction placement.")
