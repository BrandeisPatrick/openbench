"""Recompute the archived checks or test a new set of counts for one policy comparison."""

import argparse
import json
from pathlib import Path

from ..graders.collect import encode
from . import audit, pooling, selectors
from .conditional import read_counts, test_tables
from .index import ROOT

OUT = ROOT / "results"


def tables():
    audit.addresses()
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
            [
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
            ],
            pooling.summary(audit.stable_pools()),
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
            selectors.replay(audit.stable_pools()),
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export", type=Path, help="Create a new directory with recomputed tables")
    modes.add_argument("--score", type=Path, help="Test complete pre/post counts in a CSV")
    args = parser.parse_args()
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
