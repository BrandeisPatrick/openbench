"""Verify the public path study offline, or export its numerical tables."""

import argparse
from pathlib import Path

from experiments.alignment.data import encode

from . import (
    analysis,
    assignment,
    classification,
    cohort,
    pretraining,
    refit,
    robustness,
    simulation,
    single_draw,
)
from . import data as d


def compute(source=d.OUT):
    files = analysis.tables(source)
    files.update(pretraining.tables(source))
    files.update(classification.tables(source))
    files.update(robustness.tables(source))
    files.update(assignment.tables(source))
    files.update(cohort.reports(source))
    files.update(single_draw.tables(source))
    files.update(refit.tables(source))
    files[simulation.FILE] = encode(simulation.HEADER, simulation.results(source))
    files["boundary.csv"] = encode(simulation.HEADER, simulation.boundary(source))
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=d.OUT)
    p.add_argument("--export", type=Path, help="Save regenerated tables in an empty directory")
    opts = p.parse_args()
    if opts.export:
        opts.export.mkdir(exist_ok=True, parents=True)
        if any(opts.export.iterdir()):
            raise ValueError("Use an empty export folder")
    files = compute(opts.inputs)
    for key, data in files.items():
        if opts.export:
            with (opts.export / key).open("xb") as stream:
                stream.write(data)
        elif (d.OUT / key).read_bytes() != data:
            raise ValueError("Different numerical results in " + key)
    print(
        "Exported" if opts.export else "Verified",
        len(files),
        "tables for checkpoint paths and routing controls",
    )


if __name__ == "__main__":
    main()
