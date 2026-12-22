"""Reproduce the preselected Opus comparison from numerical case-level measurements."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from experiments.evidence.routing import aggregate as old
from experiments.replication import aggregate as ag
from experiments.replication import design as bank

from . import baseline, batch, calibrate, markers
from . import design as d
from . import measure as m

MAIN = "all96"
MATCHED = "matched24"
CONTROL = "disabled24"
BASE = d.VERSIONS
FOUR = ("47", "48", "5", "55")
TRANSITIONS = (("45", "46"), ("46", "47"), ("47", "48"), ("48", "5"), ("5", "55"), ("48", "55"))
CONTROLS = (("48d", "5d"), ("48", "48d"), ("5", "5d"))
TESTS = ("vs_left", "vs_right", "vs_earlier", "persistence")
SENSITIVE = ("e_spec1", "e_spec2", "e_no_prefix")
ADDITIONAL = ("prefix", "trigrams", "shape", "uncentered", "next128", "plain", *baseline.FIELDS)
STOPS = ("end_turn", "max_tokens", "refusal", "stop_sequence")
SCHEMA = ("model", "case", "task", "spec", "draw", "stop", "input", "output", *markers.FIELDS)
NUMERIC = ("input", "output", *markers.FIELDS)
LEVELS = (
    "model",
    "panel",
    "task",
    "spec",
    "n",
    *NUMERIC,
    *STOPS,
    "number_uncued_n",
    "number_uncued",
    "first_uncued",
    "last_uncued",
)
EDGE_FIELDS = (*m.EDGE, *ADDITIONAL)
CASE_FIELDS = ("panel", "case", "measure", "value")
TABLE = ("panel", "measure", "n", "mean", "low", "high", "k", "omit1", "omit2", "omit3", "omit4")
NAMES = (
    "opus_features.csv.gz",
    "opus_items.csv.gz",
    "opus_inputs.json",
    "opus_intervals.csv",
    "opus_observed.csv",
    "opus_decision.json",
)
F = bank.core.file_hash


def codes(pair):
    return "_".join(pair)


def extract(data, i, model):
    return np.asarray(
        [data[d.key(model, i, t, s, b)]["text"] for t, s, b in np.ndindex(3, 2, 2)], dtype=object
    ).reshape(3, 2, 2)


def translated(responses, transform):
    return np.asarray([transform(v) for v in responses.flat], dtype=object).reshape(responses.shape)


def uncentered(texts, a, b):
    # Direct Gram calculation without subtracting the mean across tasks.
    from experiments.evidence.routing import features as f

    result = 0
    for t in range(3):
        for u, v in product((a, b), repeat=2):
            for x, y in product(texts[u, t, 0], texts[v, t, 1]):
                result += (1 if u == v else -1) * sum(
                    f.dot(left, r) for left, r in zip(f.features(x), f.features(y), strict=True)
                )
    f.features.cache_clear()
    return 50 * result / 36


def additional(q, tail, plain, texts, a, b):
    j = []
    for view in q.views:
        difference = (view[b] - view[a]).mean(axis=2)
        j.append(float((50 / 3) * (difference[:, 0] * difference[:, 1]).sum()))
    return [
        *j,
        uncentered(texts, a, b),
        tail.edge(a, b)[0],
        plain.edge(a, b)[0],
        *baseline.distance(texts[a], texts[b]),
    ]


def per_case(texts):
    if len(texts) not in (6, 8):
        raise ValueError("Expected a full item")
    models = d.MODELS[: len(texts)]
    idx = models.index
    q = m.Situation(texts)
    tail = m.Situation(translated(texts, markers.second))
    plain = m.Situation(translated(texts, markers.plain_text))
    values = {}
    for k, name in enumerate(models):
        for feature, v in zip(m.LEVEL, q.level(k), strict=True):
            values[feature + "_" + name] = v
    collection = TRANSITIONS + CONTROLS if len(texts) == 8 else TRANSITIONS
    for pair in collection:
        a, b = map(idx, pair)
        vals = [*q.edge(a, b), *additional(q, tail, plain, texts, a, b)]
        for feature, v in zip(EDGE_FIELDS, vals, strict=True):
            values[feature + "_" + codes(pair)] = v
    window = q.window(*map(idx, FOUR))
    values.update(zip(m.WINDOW, window, strict=True))
    values["vs_left"] = values["middle"] - values["left"]
    values["vs_right"] = values["middle"] - values["right"]
    values["vs_earlier"] = values["middle"] - values["j_46_47"]
    for k in ADDITIONAL:
        values["e_" + k] = values[k + "_48_5"] - (values[k + "_47_48"] + values[k + "_5_55"]) / 2
    if len(texts) == 8:
        values["alignment"] = q.alignment(*map(idx, ("48", "5", "48d", "5d")))
        values["setting_gap"] = values["j_48d_5d"] - values["middle"]
    return values


def expected(matched):
    models = d.MODELS if matched else BASE
    names = [k + "_" + v for v in models for k in m.LEVEL]
    names.extend(
        k + "_" + codes(p)
        for p in (TRANSITIONS + CONTROLS if matched else TRANSITIONS)
        for k in EDGE_FIELDS
    )
    names.extend([*m.WINDOW, *TESTS[:3], *("e_" + k for k in ADDITIONAL)])
    if matched:
        names.extend(["alignment", "setting_gap"])
    return tuple(names)


def output_rows(data):
    for model in d.MODELS:
        for key in d.indices(model):
            _, i, t, s, _b = key
            r = data[d.key(*key)]
            yield (*key, r["stop"], r["input"], r["output"], *markers.markers(r["text"], i, t, s))


def items(data):
    subset = d.selected("48d")
    for i in range(96):
        models = d.MODELS if i in subset else BASE
        texts = np.stack([extract(data, i, v) for v in models])
        scores = per_case(texts)
        for k in expected(False):
            yield (MAIN, i, k, old.fmt(scores[k]))
        if i in subset:
            for k in expected(True):
                yield (MATCHED, i, k, old.fmt(scores[k]))


def provenance(out):
    return {
        "batch_plan": d.plan(),
        "files": {k: F(out / k) for k in NAMES[:2]},
        "sources": {
            k: F(d.ROOT / k)
            for k in (
                "protocol.md",
                "checks.md",
                "design.py",
                "measure.py",
                "markers.py",
                "baseline.md",
                "baseline.py",
                "batch.py",
                "release.py",
                "../replication/situations.tsv",
                "../replication/design.py",
                "../evidence/routing/features.py",
            )
        },
    }


def export(out, source=d.RAW):
    archived = {}
    raw = {}
    for phase in ("pilot", "rest"):
        data = batch.read(source, phase)
        info = batch.quality(data, phase)
        if info["errors"] or (phase == "pilot" and not info["ready"]):
            raise ValueError("Invalid acquisition")
        if archived.keys() & data.keys():
            raise ValueError("Overlap")
        archived.update(data)
        final = json.loads(batch.path(source, phase, "final").read_text())
        if final["state"] != "ended" or final["counts"]["succeeded"] != len(data):
            raise ValueError("Missing successes")
        raw[phase] = {
            "sha256": F(batch.path(source, phase, "answers")),
            "n": len(data),
            "start_date": final["created_at"][:10],
            "end_date": final["ended_at"][:10],
            "usd": info["usd"],
        }
    out.mkdir(parents=True, exist_ok=True)
    old.compressed(out / NAMES[0], SCHEMA, output_rows(archived))
    old.compressed(out / NAMES[1], CASE_FIELDS, items(archived))
    bank.core.write_json(out / NAMES[2], {**provenance(out), "acquisition": raw})


def validate(q, matched):
    def same(a, b):
        if not math.isclose(a, b, rel_tol=0, abs_tol=1e-10):
            raise ValueError("Inconsistent contrast")

    if tuple(q) != expected(matched) or not all(
        math.isfinite(t) and abs(t) < 600 for t in q.values()
    ):
        raise ValueError("Missing measure")
    for name in d.MODELS if matched else BASE:
        a, b, c = (q["a_" + t + "_" + name] for t in d.TASKS)
        if min(a, b, c) < -1e-9 or max(a, b, c) > 100.000001:
            raise ValueError("Invalid repeat similarity")
        same(q["c_" + name], c - (a + b) / 2)
    for p in TRANSITIONS + CONTROLS if matched else TRANSITIONS:
        suffix = "_" + codes(p)
        same(q["j" + suffix], sum(q["part_" + t + suffix] for t in d.TASKS))
        same(q["mmd" + suffix], sum(q[k + suffix] for k in baseline.FIELDS[1:]) / 3)
        same(q["j" + suffix], sum(q[k + suffix] for k in ADDITIONAL[:3]) / 3)
        same(q["no_prefix" + suffix], (q["trigrams" + suffix] + q["shape" + suffix]) / 2)
    for k in EDGE_FIELDS:
        same(
            q["excess" if k == "j" else "e_" + k],
            q[k + "_48_5"] - (q[k + "_47_48"] + q[k + "_5_55"]) / 2,
        )
    for k, p in zip(("middle", "left", "right"), ("48_5", "47_48", "5_55"), strict=True):
        same(q[k], q["j_" + p])
    for k, p in zip(TESTS[:3], ("47_48", "5_55", "46_47"), strict=True):
        same(q[k], q["middle"] - q["j_" + p])
    same(q["persistence"], q["j_48_55"] - q["right"])
    same(q["b"], 1.5 * (q["c_5"] - q["c_48"]) + 0.5 * (q["c_47"] - q["c_55"]))
    if matched:
        same(q["setting_gap"], q["j_48d_5d"] - q["middle"])


def load_items(path):
    data = {MAIN: [], MATCHED: []}
    with gzip.open(path, "rt", newline="") as fp:
        reader = csv.reader(fp)
        if next(reader) != list(CASE_FIELDS):
            raise ValueError("Wrong schema")
        for i in range(96):
            for panel in (MAIN, MATCHED):
                if panel == MATCHED and i not in d.selected("48d"):
                    continue
                values = {}
                for k in expected(panel == MATCHED):
                    row = next(reader, [])
                    if row[:3] != [panel, str(i), k] or len(row) != 4:
                        raise ValueError("Unexpected row")
                    values[k] = float(row[3])
                validate(values, panel == MATCHED)
                if panel == MATCHED and any(data[MAIN][i][k] != values[k] for k in expected(False)):
                    raise ValueError("Matched cases differ")
                data[panel].append(values)
        if next(reader, None) is not None:
            raise ValueError("Trailing row")
    return data


def load_markers(path, raw):
    data = {}
    cost = Counter()
    with gzip.open(path, "rt", newline="") as fp:
        reader = csv.reader(fp)
        if next(reader) != list(SCHEMA):
            raise ValueError("Unexpected feature schema")
        for model in d.MODELS:
            for row in d.indices(model):
                _, i, t, s, _ = row
                record = next(reader, [])
                if record[:5] != list(map(str, row)) or len(record) != len(SCHEMA):
                    raise ValueError("Missing or duplicate response")
                item = dict(zip(NUMERIC, map(int, record[6:]), strict=True))
                if (
                    record[5] not in STOPS
                    or item["input"] <= 0
                    or item["output"] < 0
                    or item["characters"] < 0
                    or any(item[x] not in (0, 1) for x in markers.FLAGS)
                ):
                    raise ValueError("Invalid API record")
                if (
                    item["empty"] != (item["characters"] == 0)
                    or item["reached128"] != (item["characters"] >= 128)
                    or item["reached256"] != (item["characters"] >= 256)
                    or item["in_input"] != markers.contains(d.prompt(i, t, s), markers.KEY[i])
                    or max(item["number_first"], item["number_last"]) > item["number"]
                ):
                    raise ValueError("Inconsistent marker")
                item["stop"] = record[5]
                data[row] = item
                phase = "pilot" if d.layout()[i][3] else "rest"
                cost[phase] += d.half_micros(model, item["input"], item["output"])
        if next(reader, None) is not None:
            raise ValueError("Extra marker row")
    for phase, amount in cost.items():
        meta = raw[phase]
        if (
            len(bytes.fromhex(meta["sha256"])) != 32
            or amount / 2_000_000 != meta["usd"]
            or len(d.schedule(phase)) != meta["n"]
        ):
            raise ValueError("Cost, plan or archive mismatch")
    return data


def summarize_markers(data):
    groups = defaultdict(list)
    dropped = defaultdict(set)
    counts = defaultdict(Counter)
    for (model, i, t, w, _), v in data.items():
        if model in FOUR:
            if v["empty"]:
                dropped["empty"].add(i)
            if v["stop"] == "max_tokens":
                dropped["cap"].add(i)
                if not v["reached128"]:
                    dropped["early_cap"].add(i)
        for phase in ([MAIN] if model in BASE else []) + (
            [MATCHED] if i in d.selected("5d") else []
        ):
            for task in (d.TASKS[t], "all"):
                for spec in (str(w + 1), "both"):
                    groups[model, phase, task, spec].append(v)
        c = counts[model]
        c["requests"] += 1
        c["empty"] += v["empty"]
        c["short"] += 1 - v["reached128"]
        c["cap"] += v["stop"] == "max_tokens"
        c["early_cap"] += v["stop"] == "max_tokens" and not v["reached128"]
        c["input"] += v["input"]
        c["output"] += v["output"]
    lines = []
    for key, items in groups.items():
        uncued = [r for r in items if not r["in_input"]]
        limits = Counter(v["stop"] for v in items)
        lines.append(
            [
                *key,
                len(items),
                *(sum(x[k] for x in items) for k in NUMERIC),
                *(limits[x] for x in STOPS),
                len(uncued),
                *(sum(x[k] for x in uncued) for k in ("number", "number_first", "number_last")),
            ]
        )
    for model, c in counts.items():
        c["usd"] = d.half_micros(model, c["input"], c["output"]) / 2_000_000
    return lines, dropped, counts


def intervals(data):
    result = {}
    rows = []
    for panel, values in data.items():
        names = expected(panel == MATCHED)
        w = m.weights(len(values))
        table = np.array([list(v.values()) for v in values])
        raw = m.bootstrap(table, w)
        adjusted = m.bootstrap(table, w, 4)
        leave = m.omitted(table)
        for j, k in enumerate(names):
            use_adjusted = panel == MAIN and k in TESTS
            mean, lo, hi = adjusted[j] if use_adjusted else raw[j]
            result[panel, k] = (mean, lo, hi, leave[:, j])
            rows.append(
                [
                    panel,
                    k,
                    len(values),
                    *ag.fmt([mean, lo, hi]),
                    4 if use_adjusted else 1,
                    *ag.fmt(leave[:, j]),
                ]
            )
    return rows, result


def decision(data, stats, dropped, counts):
    checks = {k: bool(stats[MAIN, k][1] > 0) for k in TESTS}
    checks.update({k: bool(stats[MAIN, k][0] > 0) for k in SENSITIVE})
    checks["topics"] = bool(np.all(stats[MAIN, "excess"][3] > 0))
    subsets = {}
    for key in ("empty", "cap", "early_cap"):
        kept = [v["excess"] for i, v in enumerate(data[MAIN]) if i not in dropped[key]]
        subsets[key] = {"n": len(kept), "mean": float(np.mean(kept)) if kept else None}
    units = sum(d.half_micros(k, v["input"], v["output"]) for k, v in counts.items())
    return {
        "excess": [float(t) for t in stats[MAIN, "excess"][:3]],
        "checks": checks,
        "localized": all(checks.values()),
        "matched_alignment": bool(stats[MATCHED, "alignment"][1] > 0),
        "exclude": subsets,
        "usage": counts,
        "cost_usd": units / 2_000_000,
    }


def run_analysis(out=d.OUT, write=False):
    metadata = json.loads((out / NAMES[2]).read_text())
    raw = metadata.pop("acquisition")
    if metadata != provenance(out) or set(raw) != set(batch.PHASES):
        raise ValueError("Changed scores, settings or analysis")
    data = load_items(out / NAMES[1])
    usage = load_markers(out / NAMES[0], raw)
    features, dropped, counts = summarize_markers(usage)
    lines, stats = intervals(data)
    final = decision(data, stats, dropped, counts)
    calibrate.save_csv(out / NAMES[3], TABLE, lines, write)
    calibrate.save_csv(out / NAMES[4], LEVELS, features, write)
    calibrate.save_json(out / NAMES[5], final, write)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", action="store_true", help="Rebuild case measures from private replies"
    )
    p.add_argument("--out", type=Path, default=d.OUT)
    args = p.parse_args()
    if args.export:
        export(args.out)
    print(json.dumps(run_analysis(args.out, args.export), indent=2))
