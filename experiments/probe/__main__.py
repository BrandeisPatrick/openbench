"""Recompute the archived checks or test a new set of counts for one policy comparison."""

import argparse
import json
from pathlib import Path

from ..graders.collect import encode
from . import audit, likelihood, magnitude, pooling, profile, selectors, sensitivity
from .conditional import read_counts, test_tables
from .index import ROOT

OUT = ROOT / "results"


SIM_HEADER = [
    "rule",
    "pools",
    "replies",
    "experiments",
    "blocks_mean_informative",
    "blocks_negative",
    "blocks_positive",
    "blocks_inconclusive",
    "pooled_mean_informative",
    "pooled_negative",
    "pooled_positive",
    "pooled_inconclusive",
    "event",
    "pooled_only",
    "blocks_only",
    "difference",
    "mc_se",
]


def tables():
    audit.addresses()
    pools = audit.stable_pools()
    keys = ("original", "reparsed")
    order = [audit.order(k == "reparsed").values() for k in keys]
    return {
        "coverage": encode(
            ["draws", "rows", "complete", "original", "reparsed", "both", "stable"],
            audit.coverage(),
        ),
        "order": encode(
            ["reference", *order[0]], [(k, *v.values()) for k, v in zip(keys, order, strict=True)]
        ),
        "split": encode(
            ["reference", "rows", "first_only", "last_only", "both", "neither"],
            [(k, *audit.halves(k == "reparsed")) for k in keys],
        ),
        "opus": encode(
            [
                "panel",
                "earlier",
                "later",
                "messages",
                "resolved",
                "upper_resolved",
                "unresolved",
                "upper_all",
            ],
            audit.opus(),
        ),
        "pooling": encode(
            SIM_HEADER,
            pooling.summary(pools),
        ),
        "selected": encode(
            [
                "panel",
                "selector",
                "draws",
                "test",
                "pools",
                "replies",
                "trials",
                "truth",
                "rescue",
                "additive",
                "neutral",
                "bonus",
                "several",
                "none",
                "excludes_true",
            ],
            profile.selected(pools),
        ),
        "profile": encode(
            [
                "panel",
                "selector",
                "draws",
                "test",
                "pools",
                "replies",
                "trials",
                "truth",
                "rescue",
                "additive",
                "neutral",
                "bonus",
                "several",
                "none",
                "excludes_true",
                "gains",
                "losses",
            ],
            profile.comparison(pools),
        ),
        "likelihood": encode(
            ["selector", "rival", "pools", "post_draws", "upper"], likelihood.bounds(pools)
        ),
        "magnitude": encode(
            [
                "menu",
                "selector",
                "draws",
                "pools",
                "replies",
                "trials",
                "rescue",
                "additive",
                "neutral",
                "bonus",
                "several",
                "none",
                "excludes_true",
            ],
            magnitude.simulation(pools),
        ),
        "challenge": encode(SIM_HEADER, pooling.summary(pools, ("additive",))),
        "effects": encode(
            ["rule", "pools", "k_min", "k_median", "k_max", "random_negative", "random_positive"],
            sensitivity.effects(pools),
        ),
        "histograms": encode(
            ["k", "n00", "n01", "n10", "n11", "rows", "rescue", "bonus", "additive"],
            sensitivity.histograms(pools),
        ),
        "selectors": encode(
            [
                "rule",
                "pools",
                "blocks_per_pool",
                "replies",
                "expected_negative",
                "expected_positive",
                "expected_informative",
                "prob_none",
                "prob_negative",
                "prob_positive",
                "prob_inconclusive",
            ],
            selectors.replay(pools),
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export", type=Path, help="Create a new directory with recomputed tables")
    modes.add_argument("--score", type=Path, help="Test complete pre/post counts in a CSV")
    modes.add_argument("--known-pools", type=Path, help="Test selection rules on known pools")
    modes.add_argument(
        "--fully-specified",
        type=Path,
        help="Compare the seven likelihoods assuming known pools and no extra grade shifts",
    )
    modes.add_argument(
        "--profile", type=Path, help="Retain each known pool's conditional likelihood"
    )
    modes.add_argument(
        "--known-odds",
        type=Path,
        help="Condition on later margins with independently known baseline odds",
    )
    args = parser.parse_args()
    if args.known_odds:
        with args.known_odds.open(newline="") as f:
            print(json.dumps(profile.score(f, posts_only=True), indent=2))
        return
    if args.profile:
        with args.profile.open(newline="") as f:
            print(json.dumps(profile.score(f), indent=2))
        return
    if args.fully_specified:
        with args.fully_specified.open(newline="") as f:
            pools, samples = magnitude.read_pools(f)
        print(
            json.dumps(
                {
                    "maximum_likelihood": likelihood.maximum(pools, [y for _, y in samples]),
                    "scope": "Only under the seven fully specified selection laws.",
                },
                indent=2,
            )
        )
        return
    if args.known_pools:
        with args.known_pools.open(newline="") as f:
            print(json.dumps(magnitude.score(f), indent=2))
        return
    if args.score:
        with args.score.open(newline="") as f:
            print(json.dumps(test_tables(read_counts(f)).values(), indent=2))
        return
    reports = tables()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, raw in reports.items():
            (args.export / f"{name}.csv").write_bytes(raw)
        print(f"Wrote {len(reports)} tables to {args.export}")
    else:
        if {f.stem for f in OUT.glob("*.csv")} != set(reports):
            raise ValueError("Missing or extra tables")
        for name, raw in reports.items():
            if (OUT / f"{name}.csv").read_bytes() != raw:
                raise ValueError(f"Changed {name}")
        print(f"Verified the grade index and {len(reports)} probe tables offline.")


if __name__ == "__main__":
    main()
