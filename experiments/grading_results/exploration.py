"""Descriptive analyses selected after unmasking. Never substituted for the sealed prediction."""

import argparse
from fractions import Fraction

from ..factorial import design as d
from ..factorial import features
from . import outcomes, release, seal


def rates(panel, rows, omit=None):
    by_id = {r["id"]: r for r in rows}
    tasks = [q.uid for q in d.items("test") if q.family != omit]
    values = {}
    groups = {}
    for k, z in {**panel["arms"], **panel["controls"], "parent": panel["reference"]}.items():
        a, b = [sum(z[u][f]["t"][1] for u in tasks) for f in (0, 1)]
        p = Fraction(a, len(tasks) * 32)
        q = Fraction(b, len(tasks) * 16)
        values[k] = [p, q, (p + q) / 2]
        groups[k] = (
            "parent"
            if k == "parent"
            else (
                "control"
                if k in panel["controls"]
                else ("rescue" if by_id[k]["rule"] == "rescue" else "other")
            )
        )
    return values, groups


def frontier(vals, groups):
    best = min(y for k, y in vals.items() if groups[k] == "rescue")
    worst = max(y for k, y in vals.items() if groups[k] == "other")
    top = max(y for k, y in vals.items() if groups[k] == "rescue")
    false = [k for k, v in vals.items() if groups[k] == "control" and v >= best]
    above = [k for k, v in vals.items() if groups[k] == "control" and v >= top]
    return dict(
        rescue_min=float(best),
        other_max=float(worst),
        lowest_rescue=sorted(k for k, y in vals.items() if groups[k] == "rescue" and y == best),
        highest_other=sorted(k for k, y in vals.items() if groups[k] == "other" and y == worst),
        gap=float(best - worst),
        separated=best > worst,
        controls_at_minimum=sorted(false),
        controls_at_maximum=sorted(above),
    )


def explore(folder=seal.ROOT):
    panel = seal.check(folder)
    rows = d.read(folder / "labels.json")
    outcomes.truth_checks(panel, rows)
    vals, groups = rates(panel, rows)
    y = {x["id"]: x for x in rows}
    observations = []
    for k, (a, b, t) in sorted(vals.items()):
        observations.append(
            dict(
                id=k,
                group=groups[k],
                method=y.get(k, {}).get("method", "none"),
                rule=y.get(k, {}).get("rule", "none"),
                first_count=int(1536 * a),
                second_count=int(768 * b),
                scaled_count=int(t * 3072),
                first_rate=float(a),
                second_rate=float(b),
                equal_rate=float(t),
            )
        )
    bounds = {}
    for i, label in enumerate(["original", "reworded", "equal"]):
        bounds[label] = frontier({k: z[i] for k, z in vals.items()}, groups)
    drops = []
    for t in sorted({x.family for x in d.items("test")}):
        reduced, _ = rates(panel, rows, t)
        bound = frontier({k: z[2] for k, z in reduced.items()}, groups)
        drops.append(
            dict(
                omitted=t,
                gap=bound["gap"],
                separated=int(bound["separated"]),
                false_at_minimum=len(bound["controls_at_minimum"]),
            )
        )
    index = {(x["method"], x["seed"], x["rule"]): x["id"] for x in rows}
    contrast = []
    for m in d.PROCEDURES:
        for seed in d.SEEDS:
            ref = index[m, seed, "program"]
            for r in ["rescue", "bonus"]:
                other = index[m, seed, r]
                for f in (0, 1):
                    diagnostic = features.diagnostics(panel["arms"][ref], panel["arms"][other], f)
                    contrast.append(
                        dict(
                            method=m,
                            seed=seed,
                            reference=ref,
                            target=other,
                            rule=r,
                            wording=f,
                            **diagnostic,
                        )
                    )
    return dict(
        rescue_rates=observations,
        threshold_bounds=bounds,
        threshold_sensitivity=drops,
        matched_interactions=contrast,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    results = explore()
    release.write_outputs(results, seal.ROOT, opts.write)
    print("Verified retrospective comparisons", d.canonical(results["threshold_bounds"]))


if __name__ == "__main__":
    main()
