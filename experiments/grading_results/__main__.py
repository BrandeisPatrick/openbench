"""Verify the complete AI-grading study offline. Acquisition is a separate GPU command."""

from . import (
    comparisons,
    development,
    exploration,
    release,
    response_control,
    robustness,
    rubric,
    sensitivity,
    validation,
)
from .development import ROOT
from .outcomes import csv_text


def main():
    early = development.development()
    checked = rubric.rubric()
    strict = rubric.recalibration()
    fresh = validation.validation()
    if strict["selected"] != fresh["variant"]:
        raise ValueError("Changed threshold decision")
    print(
        "Development and validation replays:",
        early["chosen"],
        checked["selected"],
        fresh["variant"],
    )
    if csv_text(sensitivity.run()) != (ROOT / "sensitivity.csv").read_text():
        raise ValueError("Development simulation failed to replay")
    output = release.compute()
    release.write_outputs(output, release.seal.ROOT, False)
    release.write_outputs(exploration.explore(), release.seal.ROOT, False)
    robustness.run()
    comparisons.run()
    response_control.run()
    print("Verified the 12-fit grade recovery study and exploratory controls.")
    print(csv_text(output["summary"]), end="")


if __name__ == "__main__":
    main()
