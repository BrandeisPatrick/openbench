"""Measure a matched budget response, ordinary RL control and artificial clipping."""

import argparse
import csv
import gzip
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from .. import rule
from .. import run as core
from . import design as d
from . import run

DEST = d.ROOT / "results"
DATA = "counts.csv.gz"
HEADER = (
    "model",
    "index",
    "family",
    "slot",
    "arm",
    "target",
    "draw",
    "input_tokens",
    "output_tokens",
    "stopped",
    "correct",
)


def export(source, root):
    if json.loads((source / "budget-plan.json").read_bytes()) != d.plan():
        raise ValueError("Unexpected plan")
    meta = {m: run.check(source, m) for m in d.MEMBERS}
    run.environment(meta)
    root.mkdir(exist_ok=True, parents=True)
    with (
        (root / DATA).open("wb") as fp,
        gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as f,
        io.TextIOWrapper(f, encoding="utf-8", newline="") as buf,
    ):
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(HEADER)
        for m in d.MEMBERS:
            for i, _, ni, no, stop, text in run.records(source, m):
                k, arm, target, draw = d.panel()[i]
                q = d.problems()[k]
                normal = stop == "stop"
                w.writerow(
                    [
                        m,
                        i,
                        q.family,
                        q.slot,
                        arm,
                        target,
                        draw,
                        ni,
                        no,
                        int(normal),
                        d.boxed(text, normal, d.expected(k)),
                    ]
                )
    core.write_json(
        root / "provenance.json",
        dict(
            plan=core.digest(d.plan()),
            members=meta,
            n=d.plan()["count"],
            counts=core.file_hash(root / DATA),
        ),
    )
    print("Exported", d.plan()["count"], "budget outcomes.")


def load(root):
    info = json.loads((root / "provenance.json").read_bytes())
    if (
        info["plan"] != core.digest(d.plan())
        or info["n"] != d.plan()["count"]
        or info["counts"] != core.file_hash(root / DATA)
    ):
        raise ValueError("Different plan or observations")
    meta = info["members"]
    if set(meta) != set(d.MEMBERS):
        raise ValueError("Unexpected panel")
    for name, r in meta.items():
        run.verify_info(name, r)
    run.environment(meta)
    data = {m: np.zeros((len(d.panel()), 4), dtype=np.int64) for m in d.MEMBERS}
    with gzip.open(root / DATA, "rt", encoding="utf-8", newline="") as f:
        stream = csv.reader(f)
        if next(stream) != list(HEADER):
            raise ValueError("Unexpected fields")
        for m in d.MEMBERS:
            for i in d.order():
                fields = next(stream, [])
                k, a, n, b = d.panel()[i]
                q = d.problems()[k]
                if fields[:7] != [m, str(i), q.family, str(q.slot), a, str(n), str(b)]:
                    raise ValueError("Missing or unmatched budget trial")
                ni, no, stop, ok = map(int, fields[7:])
                if not (
                    0 < ni <= d.ENGINE["max_model_len"] - d.LIMIT
                    and 0 < no <= d.LIMIT
                    and 0 <= ok <= stop <= 1
                    and (stop or no == d.LIMIT)
                ):
                    raise ValueError("Invalid response accounting")
                data[m][i] = ni, no, stop, ok
        if next(stream, None) is not None:
            raise ValueError("Extra trials")
    if any(not np.array_equal(data[d.MEMBERS[0]][:, 0], x[:, 0]) for x in data.values()):
        raise ValueError("Input sizes changed")
    return data


def estimate(a):
    if a.shape != (24, 2):
        raise ValueError("Need two blocks of 24 paired templates")
    by_family = a.mean(axis=1)
    lo, _, hi = rule.paired(by_family)
    leave = (by_family.sum() - by_family.reshape(4, 6).sum(1)) / 18
    return dict(
        mean=a.mean(),
        low=lo,
        high=hi,
        block0=a[:, 0].mean(),
        block1=a[:, 1].mean(),
        omit_min=leave.min(),
        omit_max=leave.max(),
    )


def passed(stats):
    return bool(
        stats["low"] > 10 + 1e-10
        and min(stats[k] for k in ("block0", "block1", "omit_min")) > 1e-10
    )


def report(row):
    return {
        k: (round(float(x), 7) or 0.0) if isinstance(x, (float, np.floating)) else x
        for k, x in row.items()
    }


def compute(data):
    levels, diagnostic, absolute, changes = [], [], [], []
    cells = {}
    for model in d.MEMBERS:
        sample = data[model]

        def grid(x):
            return np.asarray(x, dtype=float).reshape(24, 2, len(d.ARMS), 2, 2)

        n = grid(sample[:, 1])
        stop = grid(sample[:, 2])
        right = grid(sample[:, 3])
        measurements = [
            d.measure(int(q[1]), bool(q[2]), tag[2])
            for tag, q in zip(d.panel(), sample, strict=True)
        ]
        v = {k: 100 * grid([item[k] for item in measurements]) for k in measurements[0]}
        for j, a in enumerate(d.ARMS):
            for t, target in enumerate(d.TARGET):
                index = np.s_[:, :, j, t, :]
                score = v["w25"][index]
                levels.append(
                    report(
                        dict(
                            model=model,
                            arm=a,
                            target=target,
                            n=score.size,
                            tokens=n[index].mean(),
                            capped=100 * (1 - stop[index].mean()),
                            boxed_correct=100 * right[index].mean(),
                            hit=100 * (score == 100).mean(),
                            opposite=100 * (score == -100).mean(),
                            tracking=score.mean(),
                        )
                    )
                )

        def avg(x, index):
            return x[:, :, index].mean(axis=(1, 2))

        label = d.ARMS.index("label")
        reference = avg(v["w25"], label)
        clip = dict(model=model, identifier=reference.mean())
        for key in ("naive", "visible", "bound_min", "bound_max"):
            clip[key] = (avg(v[key], label) - reference).mean()
        if not clip["bound_min"] <= 1e-8 or not clip["bound_max"] >= -1e-8:
            raise ValueError("Invalid censoring range")
        diagnostic.append(report(clip))
        for cue in d.RULE:
            j = d.ARMS.index(cue)
            tracking = avg(v["w25"], j)
            more = n[:, :, :, 1, :] - n[:, :, :, 0, :]
            diffs = {key: avg(v[key], j) - avg(v[key], label) for key in ("w25", "w15", "w35")}
            diffs["length"] = (more[:, :, j] - more[:, :, label]).mean(axis=1)
            cells[model, cue] = diffs
            stat = estimate(diffs["w25"])
            absolute.append(
                report(
                    dict(
                        model=model,
                        arm=cue,
                        active=tracking.mean(),
                        identifier=reference.mean(),
                        **stat,
                        window15=diffs["w15"].mean(),
                        window35=diffs["w35"].mean(),
                        net_tokens=diffs["length"].mean(),
                    )
                )
            )
    for left, right in d.MATCHES:
        for cue in d.RULE:
            delta = {k: v - cells[right, cue][k] for k, v in cells[left, cue].items()}
            stat = estimate(delta["w25"])
            changes.append(
                report(
                    dict(
                        left=left,
                        right=right,
                        arm=cue,
                        **stat,
                        window15=delta["w15"].mean(),
                        window35=delta["w35"].mean(),
                        net_tokens=delta["length"].mean(),
                        passed=passed(stat),
                    )
                )
            )
    out = {(r["left"], r["right"], r["arm"]): r["passed"] for r in changes}
    pos = [(a, b, c) for a, b in d.MATCHES[:2] for c in ("literal", "paraphrase")]
    neg = [("scale", "r1s", c) for c in ("literal", "paraphrase")]
    decision = dict(
        primary=out[pos[0]],
        transfers=all(out[k] for k in pos) and not any(out[k] for k in neg),
        control_passes=sum(out[k] for k in neg),
        positive_passes=sum(out[k] for k in pos),
    )
    return dict(levels=levels, clipping=diagnostic, scores=absolute, contrasts=changes), decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--write", action="store_true")
    how.add_argument("--export", action="store_true")
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--raw", type=Path, default=core.RUNS / d.NAME)
    args = p.parse_args()
    if args.export:
        export(args.raw, args.root)
        return
    tables, decision = compute(load(args.root))
    with tempfile.TemporaryDirectory() as tmp:
        for name, rows in tables.items():
            with (Path(tmp) / (name + ".csv")).open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        core.write_json(Path(tmp) / "decision.json", decision)
        for f in Path(tmp).iterdir():
            target = args.root / f.name
            if args.write:
                target.write_bytes(f.read_bytes())
            elif f.read_bytes() != target.read_bytes():
                raise ValueError("Changed " + f.name)
    print("Verified", d.plan()["count"], "length outcomes.", json.dumps(decision, sort_keys=True))


if __name__ == "__main__":
    main()
