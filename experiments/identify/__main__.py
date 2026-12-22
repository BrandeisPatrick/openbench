"""Rebuild the exploratory identification and forecasting studies from numerical inputs."""

import argparse
import csv
import io
import math
from pathlib import Path

from . import (
    access,
    allocation,
    baselines,
    bounds,
    calibration,
    companions,
    design,
    limits,
    lineage,
    practical,
    predict,
    records,
    rivals,
    science,
    selection,
    specificity,
    stress,
    sun,
    sun_controls,
    transfer,
    tuning,
)


def encode(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty release")
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        for x in r.values():
            if isinstance(x, float) and not math.isfinite(x):
                raise ValueError("Nonfinite estimate")
        writer.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.items()})
    return text.getvalue()


def run(folder):
    info = records.verify(folder)
    names, blocks = records.read_grades(folder / records.RAW)
    text = records.read_openings(folder / records.OPEN)
    predictions = predict.openings(text)
    data = predict.suite_means(blocks)
    guesses, accuracy, checks = predict.controlled(data, names)
    f, s, summary = tuning.evaluate(names, data)
    utility = list(practical.benchmark_resampling(data, names))
    practical.consistency(utility, summary)
    extended, components, direct = specificity.expanded(data, names)
    tokens = records.read_tokens(folder / records.TOKENS, names)
    lengths = limits.token_means(tokens)
    changes, summary_limits = limits.run(names, data, lengths)
    if records.src.digest(design.ROOT / "lineage.md") != lineage.PLAN_HASH:
        raise ValueError("Unexpected stress-test plan")
    crossings, crossing_summary = lineage.run(names, data, lengths)
    if records.src.digest(design.ROOT / "access.md") != access.PLAN_HASH:
        raise ValueError("Unexpected access plan")
    external, external_summary = access.run(names, data, lengths, text)
    if records.src.digest(design.ROOT / "companions.md") != companions.PLAN_HASH:
        raise ValueError("Unexpected reference plan")
    controls, reference_stats, gains = companions.run(names, data, lengths)
    if records.src.digest(design.ROOT / "transfer.md") != transfer.PLAN_HASH:
        raise ValueError("Unexpected transfer plan")
    if records.src.digest(design.ROOT / "allocation.md") != allocation.PLAN_HASH:
        raise ValueError("Unexpected allocation plan")
    if records.src.digest(design.ROOT / "science.md") != science.PLAN_HASH:
        raise ValueError("Unexpected science check plan")
    sample = practical.sample(names, blocks)
    report, report_summary = science.evaluate()
    windows, panel_checks, single_domain = calibration.run(names, data, lengths)
    math_predictions, math_summary = transfer.math_checks(folder / transfer.MATH, names, data)
    if records.src.digest(design.ROOT / "bounds.md") != bounds.PLAN_HASH:
        raise ValueError("Unexpected calibration plan")
    math_limits, paired_loss = bounds.math_contrasts(folder, names, data)
    panel, choices, coverage, seed_check = selection.run(names, data, lengths)
    if records.src.digest(design.ROOT / "rivals.md") != rivals.PLAN_HASH:
        raise ValueError("Unexpected rivals plan")
    rival_rows, rival_summary = rivals.run(names, data, lengths)
    if records.src.digest(design.ROOT / "sun.md") != sun.PLAN_HASH:
        raise ValueError("Unexpected external transfer design")
    external_calls, external_effects, external_summary_sun = sun.run(names, data)
    if records.src.digest(design.ROOT / "sun_controls.md") != sun_controls.PLAN_HASH:
        raise ValueError("Unexpected external control design")
    axes, robustness, replacements = sun_controls.run(names, data)
    print(
        "Verified",
        info["grades"]["models"],
        "published configurations and",
        info["openings"]["unique_replies"],
        "local-study openings using numeric inputs.",
    )
    return {
        "opening_predictions.csv": predictions,
        "opening_summary.csv": list(predict.opening_summary(predictions)),
        "predictions.csv": guesses,
        "accuracy.csv": accuracy,
        "offsets.csv": windows,
        "baselines.csv": list(baselines.checks(names, data, lengths)),
        "suite_stress.csv": list(stress.individual_suites(names, data)),
        "shared_input.csv": list(stress.shared_input(names, data)),
        "sun_calls.csv": external_calls,
        "sun_effects.csv": external_effects,
        "sun_axes.csv": axes,
        "sun_perturbations.csv": robustness,
        "sun_replacements.csv": replacements,
        "sun_summary.csv": external_summary_sun,
        "rival_order.csv": rival_rows,
        "rival_summary.csv": rival_summary,
        "math_limits.csv": math_limits,
        "math_difference.csv": paired_loss,
        "pretraining.csv": list(bounds.pretraining()),
        "reference_offsets.csv": panel,
        "reference_choice.csv": choices,
        "agreement.csv": coverage,
        "seed_reuse.csv": seed_check,
        "centering.csv": panel_checks,
        "math_features.csv": single_domain,
        "science.csv": report,
        "science_summary.csv": report_summary,
        "stopping.csv": list(science.stopping(names, data)),
        "allocation.csv": list(allocation.score(names, blocks, tokens, data, lengths)),
        "volume.csv": list(allocation.volume(names, lengths)),
        "companion_predictions.csv": controls,
        "companions.csv": reference_stats,
        "reference_gains.csv": gains,
        "access.csv": external,
        "access_summary.csv": external_summary,
        "lineage.csv": crossings,
        "lineage_summary.csv": crossing_summary,
        "limits.csv": changes,
        "limits_summary.csv": summary_limits,
        "controls.csv": checks,
        "forecast.csv": f,
        "selection.csv": s,
        "tuning.csv": summary,
        "alternatives.csv": extended,
        "factors.csv": components,
        "specialty_baseline.csv": direct,
        "permutations.csv": list(specificity.permutation_reference(data, names)),
        "transitions.csv": specificity.transitions(data, names),
        "budget.csv": list(practical.small_budget(names, blocks, data, sample_data=sample)),
        "paired_budget.csv": list(transfer.budget(names, blocks, tokens, data, lengths, sample)),
        "math_predictions.csv": math_predictions,
        "math_summary.csv": math_summary,
        "utility.csv": utility,
        "opening_stability.csv": list(practical.opening_resampling(text)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Export recomputed estimates to an empty directory"
    )
    args = parser.parse_args()
    files = run(design.RESULTS)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        if any(args.export.iterdir()):
            raise ValueError("Use a fresh export directory")
    for f, rows in files.items():
        out = encode(rows)
        if args.export:
            (args.export / f).write_text(out)
        elif out != (design.RESULTS / f).read_text():
            raise ValueError("Changed results for " + f)
    print("Exported" if args.export else "Verified", len(files), "analyses.")


if __name__ == "__main__":
    main()
