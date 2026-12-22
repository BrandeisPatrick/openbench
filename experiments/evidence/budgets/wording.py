"""How much smaller is the estimated gain under the second request? Post hoc paired contrast."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np

from . import analyze as a
from . import design as d


def difference(values):
    """Remove the prompt-specific control, which is identical for both wordings."""
    results = {}
    for name in d.MEMBERS:
        cells = np.array(
            [
                d.measure(int(obs[1]), bool(obs[2]), trial[2])["w25"]
                for trial, obs in zip(d.panel(), values[name], strict=True)
            ]
        )
        by_cue = 100 * cells.reshape(24, 2, len(d.ARMS), 2, 2).mean(axis=(1, 3))
        results[name] = by_cue[:, d.ARMS.index("literal")] - by_cue[:, d.ARMS.index("paraphrase")]
    return results


def summarize(values):
    data = difference(values)
    return [a.report(dict(left=x, right=y, **a.estimate(data[x] - data[y]))) for x, y in d.MATCHES]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=a.DEST)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    rows = summarize(a.load(args.root))
    with (args.root / "contrasts.csv").open(newline="") as fp:
        contrasts = {(r["left"], r["right"], r["arm"]): r for r in csv.DictReader(fp)}
    for r in rows:
        first, second = (contrasts[r["left"], r["right"], k] for k in ["literal", "paraphrase"])
        if abs(float(first["mean"]) - float(second["mean"]) - r["mean"]) > 2e-7:
            raise ValueError("Estimates disagree")
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "wording.csv"
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        target = args.root / file.name
        if args.write:
            target.write_bytes(file.read_bytes())
        elif target.read_bytes() != file.read_bytes():
            raise ValueError("Wording results changed")
    print("Verified five paired changes across length instructions.")


if __name__ == "__main__":
    main()
