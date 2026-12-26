"""Recompute the attribution bounds from the archived score files."""

import argparse
import json
from pathlib import Path

from experiments.alignment.data import encode
from experiments.paths import data as d

from . import graders, opus, panel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PREVIOUS = "ae5b376f9e7902e2a36281b1f6a0a52ef76406c2"
PLAN = "24297daadae6ddde7fcfb139c4f26795b1fd62cc"


def tables():
    z, x = panel.panel()
    rules = list(panel.cuts(x))
    codes = opus.codes()
    observations = list(graders.scenarios())
    rows = {
        "grade_types": ("panel type first second count program ai rescue bonus", observations),
        "identification": (
            "types count first second scale1 scale2 offset2 radius "
            "program_ai program_rescue program_bonus ai_rescue ai_bonus rescue_bonus",
            graders.designs(observations),
        ),
        "scores": (
            "name class rank total gap solve code rewrite low high earlier_decision",
            panel.on_panel(x),
        ),
        "parent": ("name parent delta_total gap_change", panel.relative(x)),
        "cuts": ("orientation merge_calls student_calls correct wrong false abstentions", rules),
        "frontier": (
            "orientation min_correct feasible min_false wrong merge_calls student_calls correct",
            panel.frontier(rules),
        ),
        "blockers": ("criterion target min_false controls", panel.block_table(x)),
        "dominance": (
            "control comparison direction solve_num code_num rewrite_num divisor "
            "solve code rewrite",
            panel.contrasts(x),
        ),
        "task_hulls": (
            "target_average control numerator denominator weight solve_sum code_sum rewrite_sum",
            panel.signed_weights(x),
        ),
        "signed": ("name rank total score", panel.signed_example(x)),
        "hulls": (
            "coordinates name first_side numerator denominator weight z1 z2 z3 z4 z5 z6",
            panel.hulls(z, x),
        ),
        "six_calls": ("change value rules min_false", panel.six_calls(x)),
        "sensitivity": (
            "change value targets controls least_false clean_equal clean_weighted "
            "least_solve least_code least_rewrite",
            panel.sensitivities(x),
        ),
        "resamples": ("statistic value count draws fraction", panel.stability(x)),
        "opus": ("cap release standard_sum first_sum standard first", opus.ranges(codes)),
        "contrasts": (
            "cap first standard total difference low high omit_min omit_max",
            opus.crosses(codes),
        ),
        "overlap": (
            "cap omitted greatest_low least_high separation stable_split",
            opus.overlap(codes),
        ),
    }
    output = {k + ".csv": encode(h.split(), it) for k, (h, it) in rows.items()}
    inputs = {
        "previous": PREVIOUS,
        "scope": PLAN,
        "scope_sha256": d.digest(ROOT / "protocol.md"),
        "inputs": {
            k: d.digest(d.OUT / k)
            for k in (
                "predictions.csv.gz",
                "prediction_inputs.json",
                "choices.csv",
                "code_predictions.csv",
                "code_inputs.json",
            )
        },
        "reward_table_sha256": d.digest(graders.FILE),
        "open": {"seed": panel.SEED, "draws": panel.NBOOT, "cases": 48, "models": 20},
        "opus": {"seed": opus.SEED, "draws": opus.DRAWS, "cases": 48, "comparisons": 32},
        "units": panel.UNIT,
    }
    output["inputs.json"] = (json.dumps(inputs, sort_keys=True, indent=2) + "\n").encode()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write a new directory instead of comparing")
    args = parser.parse_args()
    out = tables()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for k, b in out.items():
            (args.export / k).write_bytes(b)
        print("Wrote", len(out), "files to", args.export)
    else:
        if set(out) != {p.name for p in OUT.iterdir() if not p.name.startswith(".")}:
            raise ValueError("Changed result inventory")
        for k, b in out.items():
            if b != (OUT / k).read_bytes():
                raise ValueError("Unexpected values in " + k)
        print("Verified both cutoff directions, task mixtures, grader designs and Opus tests")


if __name__ == "__main__":
    main()
