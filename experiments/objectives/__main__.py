"""Identify an expert's domain from public black-box measurements alone."""

import argparse
from collections import defaultdict
from pathlib import Path

from experiments.identify.__main__ import encode

from . import breadth, changes, diagnosis, isolated, measurement, precision, scale, transfer
from . import design as d


def run(boot=d.BOOT):
    results = defaultdict(list)
    for c, cap in enumerate(d.CAPS):
        profiles, values, null = measurement.measure(d.inputs(), c, boot)
        for key, rows in zip(
            ("isolated", "isolated_summary", "randomization"),
            isolated.isolated(cap, profiles),
            strict=True,
        ):
            results[key].extend(rows)
        for key, rows in zip(
            ("paired", "paired_summary", "randomization"),
            measurement.paired(cap, values, null),
            strict=True,
        ):
            results[key].extend(rows)
        for key, rows in zip(
            ("abstention", "abstention_summary"), isolated.reject(cap, profiles), strict=True
        ):
            results[key].extend(rows)
        if c == 0:
            for key, rows in zip(
                ("external", "external_pairs", "external_summary"),
                transfer.run(profiles[0]),
                strict=True,
            ):
                results[key].extend(rows)
        results["breadth"].extend(breadth.li_profiles(cap, profiles[0]))
        results["breadth_resamples"].extend(breadth.li_resamples(cap, profiles))
        examples, summary, scales = scale.calibration(cap, profiles)
        results["scaling"].extend(examples)
        results["scaling_resamples"].extend(summary)
        if c == 0:
            results["scaling"].extend(scale.external(scales))
            results["scaling"].extend(scale.serve(scales))
        del profiles, values, null
    results["breadth"].extend(breadth.broad_rows())
    results["breadth"].extend(breadth.controls())
    results["breadth_summary"].extend(breadth.summary(results["breadth"]))
    results["serving"].extend(breadth.cap_only())
    results["subsets"].extend(breadth.seven())
    results["distinct"].extend(breadth.distinct(results["external_pairs"]))
    results["scaling_summary"].extend(scale.summary(results["scaling"]))
    results["mixtures"].extend(scale.configurations())
    results["thresholds"].extend(scale.thresholds())
    results["edges"].extend(scale.edges())
    results["challenges"].extend(changes.challenges())
    results["precision"].extend(precision.mixture_check())
    results["edge_cuts"].extend(precision.thresholds(results["challenges"]))
    results["leave_profile"].extend(changes.leave_profile(results["challenges"]))
    results["multiplier"], results["multiplier_summary"] = changes.multiplier(boot)
    results["directions"], results["direction_summary"] = diagnosis.run(boot)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path, help="Write results in a new or empty folder")
    args = p.parse_args()
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
        if any(args.export.iterdir()):
            raise ValueError("Use an empty directory")
    tables = run()
    for key, rows in tables.items():
        file = key + ".csv"
        content = encode(rows)
        if args.export:
            (args.export / file).write_text(content)
        elif (d.OUT / file).read_text() != content:
            raise ValueError("Difference in " + file)
    print("Exported" if args.export else "Verified", len(tables), "tables on training domains")


if __name__ == "__main__":
    main()
