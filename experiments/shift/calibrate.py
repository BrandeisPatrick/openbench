"""Disjoint halves of real checkpoints create known and placebo four-release windows."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from experiments.evidence.routing import aggregate as old
from experiments.evidence.routing import run as earlier
from experiments.replication import aggregate as ag
from experiments.replication import design as bank
from experiments.replication import rerun, run

from . import design as d
from . import measure as m

RAW_OLD = run.RAW.parent / "evidence-routing-v1"
FILES = ("open_items.csv.gz", "open_inputs.json", "open_windows.csv", "open_gate.json")
HEADER = ("panel", "comparison", "size", "from", "to", "case")
SCORES = (
    *("switch_" + k for k in m.WINDOW),
    *("alternating_" + k for k in m.WINDOW),
    *("from_" + k for k in m.LEVEL),
    *("to_" + k for k in m.LEVEL),
)
REPORT = (
    "panel",
    "comparison",
    "size",
    "n",
    "measure",
    "mean",
    "low",
    "high",
    "omit_1",
    "omit_2",
    "omit_3",
    "omit_4",
)
TARGET = "base_label80"
ARM = ((2, 4), (0, 2), (0, 2), (2, 4))


def pairs():
    for panel in ("new", "repeat"):
        for a, b in (
            ("base", "label80"),
            ("norm80", "label80"),
            ("norm160", "label160"),
            ("mean", "sum"),
            ("mean", "label80"),
            ("sum", "label80"),
        ):
            for size in bank.SIZES:
                yield panel, a + "_" + b, size, size + "_" + a, size + "_" + b
    yield "rerun", "identical", "q9", "q9_parent", "q9_base"
    for size in ("q4", "q8", "q9", "sm"):
        for a in ("parent", "mix", "merge"):
            if size + "_" + a in bank.original.CANDIDATES[size]:
                yield "test", a + "_mopd", size, size + "_" + a, size + "_mopd"
    for size in ("tu", "ol"):
        for a, b in (("sft", "dpo"), ("dpo", "rlvr")):
            yield "test", a + "_" + b, size, size + "_" + a, size + "_" + b


def sources():
    prior = {v for panel, _, _, a, b in pairs() if panel == "test" for v in (a, b)}
    later = {v for panel, _, _, a, b in pairs() if panel in ("new", "repeat") for v in (a, b)}
    return sorted(prior), sorted(later)


def ncase(panel):
    return 96 if panel == "new" else 48


def read_inputs():
    a, b = sources()
    x = json.loads((old.OUT / "provenance.json").read_text())["models"]
    y = json.loads((ag.OUT / ag.META).read_text())["members"]
    rerun.provenance(ag.OUT)
    return {"test": {k: x[k]["sha256"] for k in a}, "new_repeat": {k: y[k]["sha256"] for k in b}}


def verified(first, later):
    expected = read_inputs()
    before, after = {}, {}
    for k, sha in expected["test"].items():
        if earlier.check(first, k)["sha256"] != sha:
            raise ValueError("Unexpected test inputs")
        before[k] = old.raw(first, k)[0]["test"]
    for k, sha in expected["new_repeat"].items():
        if run.check(later, k)["sha256"] != sha:
            raise ValueError("Unexpected replication inputs")
        after[k] = ag.raw_records(later, k)[0]
    return before, after


def select(text, panel, i):
    if panel == "new":
        s, t, _, _ = d.layout()[i]
        return text[i][:, [s, t], :]
    return text[i]


def one(a, b):
    if a.shape != b.shape or a.shape != (3, 2, 4):
        raise ValueError("Expected two matched sets of four draws")
    situation = m.Situation([v[:, :, lo:hi] for v, (lo, hi) in zip((a, a, b, b), ARM, strict=True)])
    return np.concatenate(
        [
            situation.window(0, 1, 2, 3),
            situation.window(0, 2, 1, 3),
            situation.level(1),
            situation.level(2),
        ]
    )


def rows(before, after):
    for panel, comparison, size, a, b in pairs():
        panel_a = before[a] if panel in ("test", "rerun") else after[a][panel]
        panel_b = (
            before[b] if panel == "test" else after[b]["repeat" if panel == "rerun" else panel]
        )
        for i in range(ncase(panel)):
            yield (
                panel,
                comparison,
                size,
                a,
                b,
                i,
                *ag.fmt(one(select(panel_a, panel, i), select(panel_b, panel, i))),
            )
        print("Reduced", panel, comparison, size, flush=True)


def provenance(path):
    return {
        "sources": read_inputs(),
        "protocol": bank.core.file_hash(d.ROOT / "protocol.md"),
        "files": {
            k: bank.core.file_hash(d.ROOT / k)
            for k in ("calibrate.py", "design.py", "measure.py", "../evidence/routing/features.py")
        },
        "input": bank.core.file_hash(path),
    }


def export(out, first=RAW_OLD, later=run.RAW):
    out.mkdir(parents=True, exist_ok=True)
    before, after = verified(first, later)
    old.compressed(out / FILES[0], (*HEADER, *SCORES), rows(before, after))
    bank.core.write_json(out / FILES[1], provenance(out / FILES[0]))


def validate(table):
    if not np.isfinite(table).all() or np.abs(table).max() > 500:
        raise ValueError("Invalid score")
    q = dict(zip(SCORES, table.T, strict=True))
    checks = [
        (q["switch_middle"], q["alternating_middle"]),
        (q["switch_middle"], q["switch_excess"] + (q["switch_left"] + q["switch_right"]) / 2),
    ]
    for k in ("switch_", "alternating_"):
        checks.extend(
            [
                (q[k + "middle"], q[k + "excess"] + (q[k + "left"] + q[k + "right"]) / 2),
                (q[k + "excess"], sum(q[k + "e_part_" + t] for t in d.TASKS)),
            ]
        )
    for k in ("from_", "to_"):
        checks.append((q[k + "c"], q[k + "a_rewrite"] - (q[k + "a_solve"] + q[k + "a_code"]) / 2))
    if any(not np.allclose(u, v, atol=5e-11, rtol=0) for u, v in checks):
        raise ValueError("Inconsistent control")


def load(out):
    if json.loads((out / FILES[1]).read_text()) != provenance(out / FILES[0]):
        raise ValueError("Changed input")
    result = {}
    with gzip.open(out / FILES[0], "rt", newline="") as inp:
        reader = csv.reader(inp)
        if next(reader) != list(HEADER + SCORES):
            raise ValueError("Invalid schema")
        for panel, comparison, size, a, b in pairs():
            data = np.empty((ncase(panel), len(SCORES)))
            for i in range(len(data)):
                row = next(reader, [])
                if (
                    row[:6] != [panel, comparison, size, a, b, str(i)]
                    or len(row) != len(SCORES) + 6
                ):
                    raise ValueError("Rows missing or out of order")
                data[i] = row[6:]
            validate(data)
            result[panel, comparison, size] = data
        if next(reader, None) is not None:
            raise ValueError("Extra row")
    for panel, comparison in dict.fromkeys((p, c) for p, c, _ in result if p in ("new", "repeat")):
        result[panel, comparison, "pool"] = np.mean(
            [result[panel, comparison, s] for s in bank.SIZES], axis=0
        )
    return result


def summarize(data):
    w = {n: m.weights(n) for n in (48, 96)}
    lines = []
    scores = {}
    for key, table in data.items():
        n = len(table)
        estimates = m.bootstrap(table, w[n])
        leave = m.omitted(table)
        for j, k in enumerate(SCORES):
            scores[(*key, k)] = estimates[j].tolist()
            lines.append([*key, n, k, *ag.fmt(estimates[j]), *ag.fmt(leave[:, j])])
    counts = sum(scores["new", TARGET, s, "switch_excess"][0] > 0 for s in bank.SIZES)
    target = scores["new", TARGET, "pool", "switch_excess"]
    placebo = scores["new", TARGET, "pool", "alternating_excess"]
    repeat = scores["rerun", "identical", "q9", "switch_excess"]
    gate = {
        "pooled": target,
        "positive_sizes": counts,
        "alternating": placebo,
        "unchanged": repeat,
        "proceed": target[1] > 0 and counts >= 2 and placebo[1] <= 0 and repeat[1] <= 0,
    }
    return lines, gate


def save_csv(path, header, lines, write):
    s = io.StringIO()
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(lines)
    if write:
        path.write_text(s.getvalue())
    elif path.read_text() != s.getvalue():
        raise ValueError("Different computed table: " + path.name)


def save_json(path, data, write):
    if write:
        bank.core.write_json(path, data)
    elif json.loads(path.read_text()) != data:
        raise ValueError("Different decision: " + path.name)


def run_analysis(out=d.OUT, write=False):
    report, gate = summarize(load(out))
    save_csv(out / FILES[2], REPORT, report, write)
    save_json(out / FILES[3], gate, write)
    return gate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Rebuild case scores from private runs")
    p.add_argument("--out", type=Path, default=d.OUT)
    args = p.parse_args()
    if args.export:
        export(args.out)
    print(json.dumps(run_analysis(args.out, args.export), indent=2))
