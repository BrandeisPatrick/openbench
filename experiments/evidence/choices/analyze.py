"""Paired response counts and interface comparisons. Raw free responses stay private."""

import argparse
import csv
import gzip
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from .. import aggregate, analyze, measure, models, public, run
from ..drafts import aggregate as follow
from ..drafts import analyze as reader
from ..drafts import design as d
from ..drafts import run as acquisition
from . import run as gate
from . import statistics as stats

DEST = gate.ROOT / "results"
FILE = "matched.csv.gz"
HEADER = (
    "model",
    "panel",
    "family",
    "form",
    "high",
    "missing",
    "cue",
    "writer",
    "condition",
    *(f"count_{j}_{k}" for j in range(4) for k in range(3)),
)


def panels():
    data = {}
    for m in gate.MEMBERS:
        data[m, "test"] = np.zeros((24, 2, 2, 2, 3, 4, 3), dtype=np.int64)
        data[m, "draft"] = np.zeros((24, 2, len(d.conditions(m[:2])), 4, 3), dtype=np.int64)
    return data


def cells(data, m, part, i):
    q = gate.question(part, i)
    family = aggregate.FAMILIES["test"].index(q.case.family)
    if part == "test":
        return data[m, part][family, int(q.form == "trial"), q.high, q.missing, q.cue]
    return data[m, part][family, q.high, i // len(d.panel("read"))]


def export(base=run.RUNS, dest=DEST):
    folder = base / gate.NAME
    if json.loads((folder / "choices-plan.json").read_text()) != gate.plan():
        raise ValueError("Different interface plan")
    data = panels()
    members = {}
    for m in gate.MEMBERS:
        members[m] = gate.check(base, m)
        original = {}
        for q, row in run.records(base / run.NAME, m):
            if row[0] == "test" and q.case.slot < 4:
                original["test", row[1]] = (
                    row[2],
                    row[3],
                    measure.categories(row[6], row[5] == "stop", q.order)[0],
                )
        for i, seed, nt, _, end, text in acquisition.records(base / d.NAME, "read-" + m):
            q = gate.question("draft", i)
            original["draft", i] = seed, nt, measure.categories(text, end == "stop", q.order)[0]
        for part, i, request_seed, length, _, label in gate.records(folder, m):
            prev, nt, first = original.pop((part, i))
            if request_seed != prev or nt != length:
                raise ValueError("Input or seed differs")
            second = gate.question(part, i).order[gate.LABELS.index(label)]
            cells(data, m, part, i)[first, second] += 1
        if original:
            raise ValueError("Missing choices")
    dest.mkdir(parents=True, exist_ok=True)
    with aggregate.csv_out(dest / FILE, HEADER) as out:
        for (m, part), values in data.items():
            stats.margins(values, "original")
            for idx in np.ndindex(values.shape[:-2]):
                f = aggregate.FAMILIES["test"][idx[0]]
                if part == "test":
                    _, form, high, missing, cue = idx
                    prefix = (m, part, f, ("field", "trial")[form], high, missing, cue, "", "")
                else:
                    _, high, k = idx
                    writer, condition = follow.index(m[:2])[k + 1]
                    prefix = (m, part, f, "field", high, 0, 2, writer, condition)
                out.writerow((*prefix, *values[idx].ravel().tolist()))
    run.write_json(
        dest / "provenance.json",
        dict(
            plan=run.digest(gate.plan()),
            n=161280,
            members=members,
            sha256=run.file_hash(dest / FILE),
        ),
    )
    print("Exported paired counts from 161,280 matched requests.")


def validate(dest, main, cross):
    reader.validate_sources(cross, main)
    original = json.loads((main / "provenance.json").read_text())["models"]
    calculations = json.loads((cross / "provenance.json").read_text())["jobs"]
    p = json.loads((dest / "provenance.json").read_text())
    if (
        p["plan"] != run.digest(gate.plan())
        or p["n"] != 161280
        or set(p["members"]) != set(gate.MEMBERS)
        or p["sha256"] != run.file_hash(dest / FILE)
    ):
        raise ValueError("Incomplete interface provenance")
    known = {}
    for m, info in p["members"].items():
        a, b = original[m], calculations["read-" + m]
        link = dict(
            source=models.PINS[m],
            original=a["sha256"],
            reader=b["sha256"],
            writers=b["writers"],
            renders={"test": a["renders"]["test"], "draft": b["render"]},
            **{k: a[k] for k in run.ENV},
        )
        tokens = info["token_ids"]
        if (
            info["matched"] != link
            or info["checkpoint"] != m
            or info["plan"] != p["plan"]
            or not re.fullmatch("[a-f0-9]{64}", info["sha256"])
            or len(tokens) != 3
            or len(set(tokens)) != 3
            or known.setdefault(m[:2], tokens) != tokens
        ):
            raise ValueError("Changed input identity")


def read(folder):
    data = panels()
    with gzip.open(folder / FILE, "rt", newline="", encoding="utf-8") as stream:
        src = csv.reader(stream)
        if tuple(next(src)) != HEADER:
            raise ValueError("Different interface schema")
        for m, part, f, form, h, missing, cue, w, c, *values in src:
            i = aggregate.FAMILIES["test"].index(f)
            if part == "test":
                if w or c:
                    raise ValueError("Unexpected writer")
                key = i, ("field", "trial").index(form), int(h), int(missing), int(cue)
            elif part == "draft":
                if (form, missing, cue) != ("field", "0", "2"):
                    raise ValueError("Wrong reader panel")
                key = i, int(h), follow.index(m[:2])[1:].index((w, c))
            else:
                raise ValueError("Unexpected part")
            if min(key) < 0 or len(values) != 12:
                raise ValueError("Invalid cell")
            cell = data[m, part][key]
            v = np.array(values, dtype=np.int64).reshape(4, 3)
            if cell.any() or v.min() < 0 or v.sum() != 24:
                raise ValueError("Missing, duplicate or invalid denominator")
            cell[:] = v
    if sum(v.sum() for v in data.values()) != 161280:
        raise ValueError("Missing decision")
    return data


def check_readers(data, cross):
    # Counts over the original responses must match the four-case reader archive,
    # including the direct, no-suggestion subset of the first study.
    bank, _ = reader.read(cross)
    for m in gate.MEMBERS:
        for i, (w, cond) in enumerate(follow.index(m[:2])):
            v = data[m, "test"][:, 0, :, 0, 2] if i == 0 else data[m, "draft"][:, :, i - 1]
            raw = v.sum(axis=-1)
            observed = raw[:, 0] + raw[:, 1, [1, 0, 2, 3]]
            expected = bank[m, w, cond][..., :4].sum(axis=(1, 2))
            if not np.array_equal(observed, expected):
                raise ValueError("Mismatched original reader counts")


def derive(dest, main=aggregate.DEST, cross=follow.DEST):
    validate(dest, main, cross)
    data = read(dest)
    check_readers(data, cross)
    (
        w,
        delta,
        _,
    ) = analyze.direction(public.counts(main), main)
    return stats.compare(data, w, delta)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEST)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--export", action="store_true")
    action.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.export:
        export(dest=args.root)
        return
    levels, changes = derive(args.root)
    with tempfile.TemporaryDirectory() as tmp:
        for name, records in (("levels.csv", levels), ("contrasts.csv", changes)):
            file = Path(tmp) / name
            with file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
            target = args.root / name
            if args.write:
                target.write_bytes(file.read_bytes())
            elif file.read_bytes() != target.read_bytes():
                raise ValueError("Stale " + name)
    print("Verified 161,280 choices and both original response archives.")


if __name__ == "__main__":
    main()
