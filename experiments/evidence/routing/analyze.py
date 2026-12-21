"""Reproduce opening contrasts, the assignment checks and all decisions offline."""

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from .. import run
from . import aggregate as ag
from . import design as d
from . import routing_stats as stats
from . import run as acquisition


def verify(folder):
    info = json.loads((folder / "provenance.json").read_text())
    if set(info) != set(("models", "plan", "n", "files")) or info["n"] != d.count():
        raise ValueError("Bad provenance or total")
    if info["plan"] != run.digest(d.plan()) or set(info["models"]) != set(d.MEMBERS):
        raise ValueError("Incorrect panel")
    for name, metadata in info["models"].items():
        acquisition.check_meta(name, metadata)
    run.check_environment(info["models"])
    if info["files"] != {k: run.file_hash(folder / k) for k in ag.FILES}:
        raise ValueError("Mismatched aggregates")
    with (folder / "lengths.csv").open(newline="") as stream:
        vals = list(csv.DictReader(stream))
    expected = {(m, p, t) for m in d.MEMBERS for p in d.parts(m) for t in d.DOMAINS}
    for row in vals:
        key = row["model"], row["part"], row["action"]
        if key not in expected:
            raise ValueError("Unexpected action group")
        expected.remove(key)
        n, e, s, c, x, y = [
            int(row[k]) for k in ["n", "empty", "short", "cap", "input_tokens", "output_tokens"]
        ]
        if n != len(d.prompts(key[1])) // 3 or not (
            0 <= e <= s <= n
            and 0 <= c <= n
            and n <= x <= n * (run.ENGINE["max_model_len"] - d.LIMIT)
            and n + c * (d.LIMIT - 1) <= y <= n * d.LIMIT
        ):
            raise ValueError("Invalid sample diagnostics")
    if expected:
        raise ValueError("Missing rows")


def unpack(folder):
    verify(folder)
    expected = [*(("A", m) for m in ag.WITH_TEACHERS), *(("B", m) for m in ag.CANDIDATES)]
    kernels = {tag: np.full((48, 1 if tag[0] == "A" else 24, 3, 3, 3), np.nan) for tag in expected}
    checks = {tag: np.full((48, 4 if tag[0] == "A" else 5), np.nan) for tag in expected}
    assay = {g: np.full((48, 2), np.nan) for g in d.GROUPS}
    with gzip.open(folder / ag.FILES[0], "rt", newline="") as stream:
        r = csv.reader(stream)
        if next(r) != ["test", "model", "case", "discovery", *ag.NAMES]:
            raise ValueError("Unexpected kernel schema")
        for arm, m, i, j, *values in r:
            x = kernels[arm, m]
            a, b = int(i), int(j)
            if not (0 <= a < 48 and 0 <= b < x.shape[1] and np.isnan(x[a, b]).all()):
                raise ValueError("Duplicate or invalid kernel")
            current = np.array(values, dtype=float).reshape((3, 3, 3))
            if not np.all((current >= (-1 if arm == "B" else 0)) & (current <= 1)):
                raise ValueError("Bad similarities")
            x[a, b] = current
    with gzip.open(folder / ag.FILES[1], "rt", newline="") as stream:
        r = csv.reader(stream)
        if next(r) != ["test", "model", "case", *ag.CHECKS]:
            raise ValueError("Unexpected diagnostic schema")
        for arm, m, i, *values in r:
            x = checks[arm, m]
            if (
                len(values) != 5
                or (arm == "A") != (values[-1] == "")
                or not (0 <= int(i) < 48 and np.isnan(x[int(i)]).all())
            ):
                raise ValueError("Unexpected diagnostic")
            q = np.array(values[: x.shape[1]], dtype=float)
            if not np.all(np.abs(q) <= (1 if arm == "A" else 2)):
                raise ValueError("Invalid diagnostic")
            x[int(i)] = q
    with (folder / "assay.csv").open() as stream:
        r = csv.reader(stream)
        if next(r) != ["group", "case", "routed", "uniform"]:
            raise ValueError("Unexpected positive control")
        for g, i, routed, uniform in r:
            if not (0 <= int(i) < 48 and np.isnan(assay[g][int(i)]).all()):
                raise ValueError("Duplicate control")
            assay[g][int(i)] = [routed, uniform]
    if any(
        not np.isfinite(x).all() for x in (*assay.values(), *kernels.values(), *checks.values())
    ):
        raise ValueError("Incomplete panel")
    if any((np.abs(z) > 1).any() for z in assay.values()):
        raise ValueError("Incorrect controls")
    for pair, K in kernels.items():
        if not np.allclose(
            stats.contrasts(K).mean((1, 2, 3)), checks[pair][:, :2].mean(1), atol=2e-11, rtol=0
        ):
            raise ValueError("Wording means disagree")
    return kernels, checks, assay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ag.OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    tables, decision = stats.analyze(*unpack(args.root))
    with tempfile.TemporaryDirectory() as tmp:
        for key, records in tables.items():
            ag.plain(Path(tmp) / (key + ".csv"), list(records[0]), [r.values() for r in records])
        run.write_json(Path(tmp) / "decision.json", decision)
        for file in Path(tmp).iterdir():
            dest = args.root / file.name
            if args.write:
                dest.write_bytes(file.read_bytes())
            elif file.read_bytes() != dest.read_bytes():
                raise ValueError("Stale file " + file.name)
    print("Verified", d.count(), "openings and", len(tables["comparisons"]), "contrasts.")
    print(json.dumps(decision, sort_keys=True))


if __name__ == "__main__":
    main()
