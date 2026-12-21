"""Post hoc sensitivity of the overlap certificate to omitting each checkpoint group.

This calculation was added after finding the common-baseline intersection. It has
no bearing on the prespecified decision. It uses no fitted classification rule.
"""

import argparse
import json
import tempfile
from pathlib import Path

from . import aggregate, geometry, public, run


def derive(counts):
    points = {
        m: tuple(geometry.totals(panel).sum(axis=(0, 1)).tolist())
        for (m, part), panel in counts.items()
        if part == "test"
    }
    result = {}
    for key, (positive, negative) in geometry.GROUPS.items():
        groups = sorted({m[:2] for m, _ in (*positive, *negative)})
        panel = {}
        for omit in groups:
            a = [pair for pair in positive if pair[0][:2] != omit]
            b = [pair for pair in negative if pair[0][:2] != omit]
            if not a or not b or any(x[:2] != y[:2] for x, y in (*a, *b)):
                raise ValueError("Undefined group comparison")
            panel[omit] = {
                "students": len(a),
                "controls": len(b),
                "certificate": geometry.certify(points, a, b, 24 * 2 * geometry.PER_BLOCK),
            }
        result[key] = panel
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=aggregate.DEST)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    public.validate_provenance(args.root)
    counts = public.counts(args.root)
    result = derive(counts)
    original = json.loads((args.root / "geometry.json").read_text())["overlap"]
    for k, panel in result.items():
        if original[k]["all"] is None and any(r["certificate"] for r in panel.values()):
            raise ValueError("Dropping groups cannot create an intersection")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "cohorts.json"
        run.write_json(file, result)
        other = args.root / file.name
        if args.write:
            other.write_bytes(file.read_bytes())
        elif other.read_bytes() != file.read_bytes():
            raise ValueError("Stale " + file.name)
    print("Verified all nine post hoc group omissions.")


if __name__ == "__main__":
    main()
