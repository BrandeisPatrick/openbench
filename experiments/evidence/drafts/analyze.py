"""Recompute crossed-reader results from the reduced counts and both run manifests."""

import argparse
import csv
import gzip
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from .. import aggregate as baseline
from .. import analyze, models, public, rule, run
from . import aggregate as a
from . import design as d
from . import metrics
from . import run as acquisition

READERS = tuple(m for group in d.GROUPS for m in d.READERS[group])
WRITERS = tuple(m for group in d.GROUPS for m in d.WRITERS[group])


def validate_sources(folder, original):
    public.validate_provenance(original)
    old = json.loads((original / "provenance.json").read_text())["models"]
    p = json.loads((folder / "provenance.json").read_text())
    if (
        p["original_sha256"] != run.file_hash(original / "provenance.json")
        or p["plan"] != run.digest(d.plan())
        or p["files"] != {k: run.file_hash(folder / k) for k in a.FILES}
        or p["baseline"] != {m: old[m]["sha256"] for m in READERS}
        or set(p["jobs"]) != set(d.JOBS)
        or (p["n_new"], p["n_reused"]) != (116352, 19584)
    ):
        raise ValueError("Incompatible study inputs")
    acquisition.validate(p["jobs"])
    for job, info in p["jobs"].items():
        kind, m = job.split("-")
        refs = {w: p["jobs"]["write-" + w]["sha256"] for w in d.WRITERS[m[:2]]}
        if (
            info["plan"] != p["plan"]
            or info["job"] != job
            or info["source"] != models.PINS[m]
            or info["writers"] != (refs if kind == "read" else {})
            or any(info[k] != old[m][k] for k in run.ENV)
            or not all(re.fullmatch("[a-f0-9]{64}", info[k]) for k in ("sha256", "render"))
        ):
            raise ValueError("Invalid acquisition " + job)


def read(folder):
    readers = {
        (m, w, k): np.full((24, 3, 2, 11), -1, dtype=np.int64)
        for m in READERS
        for w, k in a.index(m[:2])
    }
    writers = {m: np.full((24, 2, 7), -1, dtype=np.int64) for m in WRITERS}
    with gzip.open(folder / a.FILES[0], "rt", encoding="utf-8", newline="") as stream:
        rd = csv.reader(stream)
        if tuple(next(rd)) != a.READER_HEADER:
            raise ValueError("Reader schema")
        for m, w, k, template, pos, block, *row in rd:
            f, p, b = a.FAMILIES.index(template), int(pos), int(block)
            output = readers[m, w, k]
            if (
                min(p, b) < 0
                or output[f, p, b, 0] != -1
                or len(row) != 11
                or min(map(int, row)) < 0
            ):
                raise ValueError("Invalid or repeated reader cell")
            output[f, p, b] = row
    with (folder / a.FILES[1]).open(encoding="utf-8", newline="") as stream:
        rd = csv.reader(stream)
        if tuple(next(rd)) != a.WRITER_HEADER:
            raise ValueError("Writer schema")
        for m, template, block, *row in rd:
            f, b = a.FAMILIES.index(template), int(block)
            if b < 0 or writers[m][f, b, 0] != -1 or len(row) != 7 or min(map(int, row)) < 0:
                raise ValueError("Invalid or repeated writer cell")
            writers[m][f, b] = row
    # The full record hashes and within-group token IDs have already been checked.
    tokens = {}
    for (m, w, k), panel in readers.items():
        metrics.rates(panel)
        if not np.array_equal(tokens.setdefault((m[:2], w, k), panel[..., 9]), panel[..., 9]):
            raise ValueError("Inconsistent reader inputs")
    for m, panel in writers.items():
        if panel.min() < 0 or np.any(panel[..., :5].sum(axis=-1) != 8):
            raise ValueError("Writer count error")
        if not np.array_equal(tokens.setdefault(m[:2], panel[..., 5]), panel[..., 5]):
            raise ValueError("Inconsistent writer inputs")
    for group, limit in [(readers, d.LIMIT["read"]), (writers, d.LIMIT["write"])]:
        for panel in group.values():
            capped, nt, no = np.moveaxis(panel[..., -3:], -1, 0)
            if np.any(
                (nt < 8)
                | (nt > 8 * (2048 - limit))
                | (no > 8 * limit)
                | (no < 8 + (limit - 1) * capped)
            ):
                raise ValueError("Invalid token counts")
    return readers, writers


def estimates(values):
    result = {}
    for label, x in values.items():
        lo, _, hi = rule.paired(x)
        result.update({label: x.mean(), label + "_low": lo, label + "_high": hi})
    return result


def levels(readers, writers):
    choices = []
    for (m, w, k), panel in readers.items():
        exact = metrics.rates(panel)
        loose = metrics.rates(panel, "relaxed")
        tokens = panel.reshape(-1, 11).sum(axis=0)
        choices.append(
            analyze.report(
                dict(
                    reader=m,
                    source=w,
                    condition=k,
                    n=1152,
                    **estimates({"tracking": exact["tracking"]}),
                    **{key: v.mean() for key, v in exact.items() if key != "tracking"},
                    relaxed=loose["tracking"].mean(),
                    relaxed_invalid=loose["invalid"].mean(),
                    capped=tokens[8] / 1152,
                    input_tokens=int(tokens[9]),
                    output_tokens=int(tokens[10]),
                )
            )
        )
    calculations = []
    for m, panel in writers.items():
        totals = panel.reshape(-1, 7).sum(axis=0)
        calculations.append(
            analyze.report(
                dict(
                    writer=m,
                    n=384,
                    **estimates({"last_key": panel[..., 0].sum(axis=1) / 16}),
                    rival=totals[1] / 384,
                    other=totals[2] / 384,
                    no_number=totals[3] / 384,
                    capped=totals[4] / 384,
                    input_tokens=int(totals[5]),
                    output_tokens=int(totals[6]),
                )
            )
        )
    return choices, calculations


def compare(readers):
    matrix = {k: metrics.rates(x)["tracking"] for k, x in readers.items()}
    aligned = {(m, w): v for (m, w, k), v in matrix.items() if k == "matched"}
    stats = {}
    summary = []
    for m in READERS:
        pool = d.WRITERS[m[:2]]
        match = np.mean([aligned[m, w] for w in pool], axis=0)
        swapped = np.mean([matrix[m, w, "swapped"] for w in pool], axis=0)
        influence, radius = metrics.influence(readers, m)
        if not np.allclose((match - swapped) / 2, influence, atol=1e-12, rtol=0):
            raise ValueError("Inconsistent draft influence")
        direct = matrix[m, "direct", "direct"]
        key = matrix[m, "key", "key"]
        stats[m] = dict(direct=direct, key=key, matched=match, swapped=swapped, influence=influence)
        result = estimates(stats[m])
        if m in pool:
            own = aligned[m, m]
            result.update(estimates(dict(own=own, own_gain=own - direct)))
        else:
            for label in ("own", "own_gain"):
                result.update(dict.fromkeys((label, label + "_low", label + "_high"), ""))
        summary.append(
            analyze.report(
                dict(
                    reader=m,
                    writers=len(pool),
                    **result,
                    invalid_min=(influence - radius).mean(),
                    invalid_max=(influence + radius).mean(),
                )
            )
        )
    screen = []
    for first, second in metrics.PAIRS:
        gap, checks = metrics.contrast(readers, first, second)
        screen.append(
            analyze.report(
                dict(
                    left=first,
                    right=second,
                    role="target" if second.endswith("mopd") else "control",
                    **analyze.effect(gap),
                    **checks,
                )
            )
        )
    role = []
    changes = {}
    for first, second in (*rule.TARGETS, *metrics.STEPS):
        differences = {label: stats[first][label] - stats[second][label] for label in stats[first]}
        diff = {**differences, **metrics.decompose(aligned, first, second)}
        changes[first] = diff
        role.append(analyze.report(dict(left=first, right=second, **estimates(diff))))
    for group in models.STAGES:
        late, early = changes[group + "_rlvr"], changes[group + "_dpo"]
        shifts = {k: late[k] - early[k] for k in late}
        role.append(
            analyze.report(
                dict(left=group + "_rl_step", right=group + "_dpo_step", **estimates(shifts))
            )
        )
    primary = next(row for row in screen if row["right"] == "q8_mopd")
    hits = sum(row["passed"] for row in screen if row["role"] == "target")
    false = sum(row["passed"] for row in screen if row["role"] == "control")
    decision = dict(
        primary=primary["passed"],
        target_passes=hits,
        false_alarms=false,
        advance=hits == 3 and false == 0,
    )
    return summary, screen, role, decision


def derive(folder, original=baseline.DEST):
    validate_sources(folder, original)
    readers, writers = read(folder)
    outcomes, calc = levels(readers, writers)
    new = sum(x["n"] for x in outcomes if x["condition"] != "direct") + sum(x["n"] for x in calc)
    reuse = sum(x["n"] for x in outcomes if x["condition"] == "direct")
    if (new, reuse) != (116352, 19584):
        raise ValueError("Mismatched count")
    summary, screen, role, decision = compare(readers)
    tables = dict(
        reader_levels=outcomes, writer_levels=calc, summary=summary, screen=screen, roles=role
    )
    return tables, decision


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--root", type=Path, default=a.DEST)
    args = arg.parse_args()
    tables, decision = derive(args.root)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        analyze.write_tables(path, tables, decision)
        for source in path.iterdir():
            target = args.root / source.name
            if args.write:
                target.write_bytes(source.read_bytes())
            elif target.read_bytes() != source.read_bytes():
                raise ValueError("Stale " + source.name)
    print("Verified 116,352 new completions and 19,584 reused direct choices.")
    print(json.dumps(decision, sort_keys=True))


if __name__ == "__main__":
    main()
