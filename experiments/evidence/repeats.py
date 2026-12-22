"""Exploratory decomposition of exact two-draw answer agreement and oracle coverage."""

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from . import aggregate, analyze, models, probes, public, rule, run

DATA = "repeated.csv.gz"
META = "repeat_inputs.json"
FORMS = ("field", "trial", "matched", "work")
FAMILIES = aggregate.FAMILIES["test"]
HEADER = (
    "model",
    "form",
    "family",
    "high",
    "missing",
    *(f"count_{i}{j}" for i in range(4) for j in range(4)),
)
OUTCOMES = (
    "agreement",
    "both_correct",
    "same_error",
    "both_invalid",
    "accuracy",
    "any_correct",
    "gain",
    "same_wrong_number",
    "same_wrong_unknown",
)
SIZES = {"short": 288, "matched": 18, "work": 18}  # pairs per template at fixed relevance


def matching_slots():
    """Confirm the alignment of the complete question before changing its last line."""
    short = probes.tasks("test")
    lookup = {
        (q.case.family, q.case.slot, q.high, q.missing, q.cue, q.pos, q.block): q
        for q in short
        if q.form == "field"
    }
    slots = {}
    for q in probes.tasks("work"):
        r = lookup[q.case.family, q.case.slot, q.high, q.missing, q.cue, q.pos, q.block]
        if q.order != r.order or q.prompt().rsplit("\n", 1)[0] != r.prompt().rsplit("\n", 1)[0]:
            raise ValueError("Work and short inputs differ before the final line")
        if slots.setdefault(q.case.family, q.case.slot) != q.case.slot:
            raise ValueError("Unmatched work slot")
    return [slots[name] for name in FAMILIES]


def joint(values):
    """Collapse slot, advice and position, retaining both blocks as an ordered outcome."""
    if (
        values.ndim != 7
        or values.shape[2:] != (2, 2, 3, 3, 2)
        or not np.isin(values, range(4)).all()
    ):
        raise ValueError("Unexpected choice shape or label")
    codes = values[..., 0] * 4 + values[..., 1]
    return np.eye(16, dtype=np.int64)[codes].sum(axis=(1, 4, 5)).reshape(len(values), 2, 2, 4, 4)


def inputs(root):
    return {file: run.file_hash(root / file) for file in (DATA, "provenance.json")}


def export(raw, root):
    public.validate_provenance(root)
    sources = json.loads((root / "provenance.json").read_bytes())["models"]
    slot = matching_slots()
    with aggregate.csv_out(root / DATA, HEADER) as out:
        for m in models.ROSTER:
            if run.check(raw, m) != sources[m]:
                raise ValueError("Unexpected release")
            x = aggregate.read_model(raw, m)
            field = x["test"][:, :, 0, ..., 0]
            groups = (
                field,
                x["test"][:, :, 1, ..., 0],
                field[np.arange(24), slot][:, None],
                x["work"][:, :, 0, ..., 0],
            )
            for form, values in zip(FORMS, groups, strict=True):
                counts = joint(values)
                for f, h, u in np.ndindex(24, 2, 2):
                    out.writerow([m, form, FAMILIES[f], h, u, *counts[f, h, u].ravel()])
    run.write_json(root / META, inputs(root))


def validate_form(key, x, original, agreements):
    m, form = key
    n = 9 if form in ("matched", "work") else 72
    if x.shape != (24, 2, 2, 4, 4) or np.any(x < 0) or np.any(x.sum(axis=(-2, -1)) != n):
        raise ValueError("Wrong pair count")
    if form == "matched":
        return
    part = "work" if form == "work" else "test"
    arrays = original[m, part][:, int(form == "trial"), ..., 1:5]
    # Public work marginals pool blocks. Short marginals retain both draws.
    expected = arrays.sum(axis=(3, 4))
    observed = np.stack([x.sum(axis=-1), x.sum(axis=-2)], axis=-2)
    if part == "work":
        observed = observed.sum(axis=-2, keepdims=True)
    if not np.array_equal(expected, observed):
        raise ValueError("Paired marginals changed")
    if m[:2] not in rule.STAGES:
        original_mean = agreements[m, m, form, "exact"][:, 0]
        hits = x.trace(axis1=3, axis2=4).sum(axis=(1, 2))
        if not np.allclose(hits, original_mean * n * 4, rtol=0, atol=1e-8):
            raise ValueError("Draw agreement changed")


def load(root):
    public.validate_provenance(root)
    if inputs(root) != json.loads((root / META).read_bytes()):
        raise ValueError("Repeat data changed")
    counts = public.counts(root)
    matches = public.matches(root)
    source = {
        (m, f): np.full((24, 2, 2, 4, 4), -1, dtype=np.int64) for m in models.ROSTER for f in FORMS
    }
    with gzip.open(root / DATA, "rt", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(HEADER):
            raise ValueError("Bad count columns")
        for m, f, family, h, u, *cells in reader:
            if h not in ("0", "1") or u not in ("0", "1"):
                raise ValueError("Bad condition")
            entry = source[m, f][FAMILIES.index(family), int(h), int(u)]
            if entry.min() != -1 or len(cells) != 16 or min(map(int, cells)) < 0:
                raise ValueError("Repeated or malformed entry")
            entry[:] = np.array(cells, dtype=np.int64).reshape(4, 4)
    for key, table in source.items():
        validate_form(key, table, counts, matches)
    for model in models.ROSTER:
        if np.any(source[model, "matched"] > source[model, "field"]):
            raise ValueError("Subset exceeds field count")
    return source


def rates(x, missing):
    """x has shape (templates, two possible facts, draw 0, draw 1)."""
    if x.ndim != 4 or x.shape[1:] != (2, 4, 4) or missing not in (0, 1) or np.any(x < 0):
        raise ValueError("Bad pair table")
    key = np.array([2, 2] if missing else [0, 1]).reshape(2, 1, 1)
    a, b = np.indices((4, 4))
    total = x.sum(axis=(1, 2, 3))
    if np.any(total == 0):
        raise ValueError("No observed pairs")

    def rate(mask):
        return (x * mask).sum(axis=(1, 2, 3)) / total

    both = rate((a == key) & (b == key))
    error = rate((a == b) & (a != key) & (a != 3))
    invalid = rate((a == 3) & (b == 3))
    agree = rate(a == b)
    accuracy = (rate(a == key) + rate(b == key)) / 2
    either = rate((a == key) | (b == key))
    gain = rate((a == key) ^ (b == key)) / 2
    if not np.allclose(agree, both + error + invalid) or not np.allclose(either, accuracy + gain):
        raise ValueError("Agreement or coverage identity failed")
    number = rate((a == b) & (a != key) & (a < 2))
    unknown = rate((a == 2) & (b == 2) & (key != 2))
    if not np.allclose(error, number + unknown):
        raise ValueError("Repeated error components disagree")
    return np.column_stack([agree, both, error, invalid, accuracy, either, gain, number, unknown])


def estimates(values):
    draws = rule.weights(24) @ values
    rows = {}
    for j, key in enumerate(OUTCOMES):
        lo, _, hi = rule.interval(draws[:, j])
        rows.update({key: values[:, j].mean(), key + "_low": lo, key + "_high": hi})
    return rows


def results(source):
    levels, changes = [], []
    pairs = (*rule.RIVALS, *rule.SHAMS)
    for mode, n in SIZES.items():
        for u in range(2):
            meta = dict(panel=mode, missing=u, pairs=24 * n)
            table = {}
            for m in models.ROSTER:
                x = source[m, "field"] + source[m, "trial"] if mode == "short" else source[m, mode]
                values = rates(x[:, :, u], u)
                table[m] = values
                levels.append(analyze.report(dict(model=m, **meta, **estimates(values))))
            for a, b in pairs:
                changes.append(
                    analyze.report(dict(left=a, right=b, **meta, **estimates(table[a] - table[b])))
                )
            for g in rule.STAGES:
                s, d, r = (table[g + "_" + k] for k in ("sft", "dpo", "rlvr"))
                changes.append(
                    analyze.report(
                        dict(
                            left=g + "_rl_step",
                            right=g + "_dpo_step",
                            **meta,
                            **estimates((r - d) - (d - s)),
                        )
                    )
                )
    return {"repeat_levels.csv": levels, "repeat_changes.csv": changes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--write", action="store_true")
    p.add_argument("--root", type=Path, default=aggregate.DEST)
    p.add_argument("--raw", type=Path, default=run.RUNS / run.NAME)
    args = p.parse_args()
    if args.export:
        export(args.raw, args.root)
        return
    tables = results(load(args.root))
    with tempfile.TemporaryDirectory() as temp:
        for name, rows in tables.items():
            file = Path(temp) / name
            with file.open("w", newline="") as out:
                w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            target = args.root / name
            if args.write:
                target.write_bytes(file.read_bytes())
            elif target.read_bytes() != file.read_bytes():
                raise ValueError("Changed table " + name)
    print("Verified 36 paired-sample panels, 216 levels and 144 comparisons.")


if __name__ == "__main__":
    main()
