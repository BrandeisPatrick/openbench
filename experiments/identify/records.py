"""Read the published grades and local openings. Export numbers only, without text or IDs."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from experiments.evidence.routing import aggregate as earlier
from experiments.evidence.routing import features
from experiments.replication import aggregate as later
from experiments.replication import design as d
from experiments.weighting import data as src

from . import design as spec
from . import transfer

RAW = "counts.csv.gz"
TOKENS = "output_tokens.csv.gz"
OPEN = "openings.csv"
META = "inputs.json"
GRADES = ("correct", "capped")
QUESTION = ["suite", "item", "cap", "metric"]
KERNELS = ["group", "update", "case", "task", "r0", "w0", "r1", "w1", "between"]


def source_arrays(repo):
    """Check exactly the 962 source hashes, summary grades and menu definitions."""
    repo = repo.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if revision != src.SOURCE:
        raise ValueError("Use the pinned DN-MOPD revision.")
    root = repo / "reproduce/data"
    models = root / "models.csv"
    cells = root / "cells.jsonl"
    with models.open(newline="") as f:
        info = {row["model"]: row for row in csv.DictReader(f)}
    if len(info) != 80 or len({v["model_identity_sha256"] for v in info.values()}) != 80:
        raise ValueError("Unexpected model roster")
    for size in spec.SIZES:
        for suffix in spec.MENU:
            row = info[spec.model(size, suffix)]
            if (row["size"], row["updates"], row["training_seed"]) != (size, "80", "42"):
                raise ValueError("Not a matched training run")
    files = [models, cells]
    arrays = {}
    token_totals = {}
    orders = {}
    for line in cells.read_text().splitlines():
        head = json.loads(line)
        m, s, c = head["model"], head["suite"], head["cap"]
        key = m, s, c
        if key in arrays or c not in spec.CAPS or s not in spec.SUITES or m not in info:
            raise ValueError("Unexpected source scores")
        path = root / "scores" / s / f"cap{c}" / (m + ".jsonl")
        files.append(path)
        entries = [json.loads(x) for x in path.read_text().splitlines()]
        grades = src.cell(entries, head, info[m])
        order = sorted(grades)
        if orders.setdefault(s, order) != order:
            raise ValueError("Question mismatch")
        count = {(r["id"], r["input_sha256"]): r["cap_hits"] for r in entries}
        v = np.array([[grades[i], count[i]] for i in order])
        draws = spec.SUITES[s][1]
        if (
            v.dtype.kind not in "iu"
            or v.min() < 0
            or v.max() > draws
            or not head["cap_hit_check"]
            or abs(v[:, 1].mean() / draws - head["cap_hit_rate"]) > 1e-9
        ):
            raise ValueError("Bad truncation counts")
        arrays[key] = v
        # Rounded item means (0.01 token) uniquely identify totals for n <= 64.
        mean = {(r["id"], r["input_sha256"]): r["mean_tokens"] for r in entries}
        totals = np.array([round(mean[i] * draws) for i in order])
        if (
            draws > 64
            or totals.min() <= 0
            or totals.max() > draws * c
            or abs(totals.mean() / draws - head["mean_output_tokens"]) > 1e-8
            or any(
                abs(mean[i] * draws - u) > 0.005 * draws + 1e-8
                for i, u in zip(order, totals, strict=True)
            )
        ):
            raise ValueError("Unexpected output length totals")
        token_totals[key] = totals
    digest = {p.relative_to(root).as_posix(): src.digest(p) for p in files}

    if (
        len(files) != 962
        or hashlib.sha256(json.dumps(digest, sort_keys=True).encode()).hexdigest()
        != src.SOURCE_HASH
    ):
        raise ValueError("Changed model roster or source measurements")
    if len({v for q in orders.values() for _, v in q}) != 1243:
        raise ValueError("Unexpected problem overlap")
    return arrays, sorted(info), token_totals


def encode_tokens(totals, names):
    for s, (n, _) in spec.SUITES.items():
        for c in spec.CAPS:
            block = np.stack([totals[m, s, c] for m in names], axis=1)
            for i in range(n):
                yield [s, i, c, *block[i]]


def read_tokens(path, names):
    out = {}
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != QUESTION[:3] + list(names):
            raise ValueError("Length columns differ from grade columns")
        for s, (n, draws) in spec.SUITES.items():
            arr = np.empty((n, 2, len(names)))
            for j, c in enumerate(spec.CAPS):
                for i in range(n):
                    row = next(reader, [])
                    if row[:3] != [s, str(i), str(c)] or len(row) != 3 + len(names):
                        raise ValueError("Unexpected count or question position")
                    arr[i, j] = [int(v) for v in row[3:]]
                if arr[:, j].min() <= 0 or arr[:, j].max() > c * draws:
                    raise ValueError("Impossible lengths")
            out[s] = arr
        if next(reader, None) is not None:
            raise ValueError("Unexpected token rows")
    return out


def encode_grades(arrays, names):
    for s, (n, _) in spec.SUITES.items():
        for c in spec.CAPS:
            for j, k in enumerate(GRADES):
                block = np.stack([arrays[m, s, c][:, j] for m in names], axis=1)
                for i in range(n):
                    yield [s, i, c, k, *block[i]]


def read_grades(path):
    """Return counts per suite as item x cap x metric x configuration."""
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f)
        head = next(reader)
        names = head[len(QUESTION) :]
        if head[: len(QUESTION)] != QUESTION or len(names) != 80 or names != sorted(set(names)):
            raise ValueError("Malformed model list")
        out = {}
        for s, (n, draws) in spec.SUITES.items():
            arr = np.empty((n, len(spec.CAPS), 2, len(names)), dtype=np.float64)
            for j, c in enumerate(spec.CAPS):
                for k, label in enumerate(GRADES):
                    for i in range(n):
                        row = next(reader, [])
                        if row[:4] != [s, str(i), str(c), label] or len(row) != len(head):
                            raise ValueError("Unexpected question, setting or missing score")
                        arr[i, j, k] = [int(x) for x in row[4:]]
            if arr.min() < 0 or arr.max() > draws:
                raise ValueError("Scores out of range")
            out[s] = arr
        if next(reader, None) is not None:
            raise ValueError("Unexpected data after last item")
    return names, out


def pairs(a, b, within=False):
    """Per-task cosine and prefix similarities averaged over equally weighted views."""
    idx = itertools.combinations(range(4), 2) if within else itertools.product(range(4), repeat=2)
    values = [sum(features.dot(x, y) for x, y in zip(a[i], b[j], strict=True)) / 3 for i, j in idx]
    return math.fsum(values) / len(values)


def metrics(arm):
    r = (pairs(arm[0], arm[0], True) + pairs(arm[1], arm[1], True)) / 2
    w = pairs(arm[0], arm[1])
    return r, w


def opening_rows(arm, group):
    """Each entry contains all samples for one size in its original order."""
    for i, t in np.ndindex(48, 3):

        def featurize(block):
            return [[features.features(txt) for txt in form] for form in block]

        views = {name: featurize(array[i, t]) for name, array in arm.items()}
        levels = {name: metrics(view) for name, view in views.items()}
        for u, (a, b) in spec.comparisons(group).items():
            cross = sum(pairs(views[a][k], views[b][k]) for k in (0, 1)) / 2
            yield [group, u, i, t, *(f"{v:.12f}" for v in [*levels[a], *levels[b], cross])]
        features.features.cache_clear()


def source_openings(runs):
    if d.prompts("repeat") != d.original.prompts("test"):
        raise ValueError("Different repeated prompts")
    p0 = json.loads((earlier.OUT / "provenance.json").read_text())["models"]
    p1 = json.loads((later.OUT / "provenance.json").read_text())["members"]
    links = {}
    rows = []
    for group, members in spec.LINES.items():
        use_repeat = group.startswith("d")
        arm = {}
        token_digests = set()
        for suffix in members:
            if use_repeat:
                name = "q" + group[1] + "_" + suffix
                folder = runs / d.NAME
                path = folder / (name + ".jsonl")
                record = p1[name]
                texts = later.raw_records(folder, name)[0]["repeat"]
                token_digests.add(record["renders"]["repeat"])
            else:
                name = group + "_" + suffix
                folder = runs / d.original.NAME
                path = folder / ("route-" + name + ".jsonl")
                record = p0[name]
                texts = earlier.raw(folder, name)[0]["test"]
                token_digests.add(record["renders"]["test"])
            sha = src.digest(path)
            if sha != record["sha256"] or texts.shape != (48, 3, 2, 4):
                raise ValueError("Changed local archive")
            links[group + "_" + suffix] = sha
            arm[suffix] = texts
        if len(token_digests) != 1:
            raise ValueError("Different inputs within project and size")
        rows.extend(opening_rows(arm, group))
    return rows, links


def read_openings(path):
    with path.open(newline="") as f:
        r = csv.reader(f)
        if next(r) != KERNELS:
            raise ValueError("Wrong kernel header")
        out = {(g, u): np.full((48, 3, 5), np.nan) for g in spec.LINES for u in spec.comparisons(g)}
        for g in spec.LINES:
            for i, t in np.ndindex(48, 3):
                for u in spec.comparisons(g):
                    row = next(r, [])
                    if len(row) != 9 or row[:4] != [g, u, str(i), str(t)]:
                        raise ValueError("Unexpected model or scenario")
                    out[g, u][i, t] = [float(v) for v in row[4:]]
        if next(r, None) is not None:
            raise ValueError("Trailing scores")
    for block in out.values():
        if not np.isfinite(block).all() or block.min() < 0 or block.max() > 1:
            raise ValueError("Invalid similarity")
    return out


def metadata(folder, links):
    return {
        "plan": spec.PLAN,
        "protocol_sha256": spec.PLAN_HASH,
        "limits_plan": "2d99edc9452e64fa1e93a72ac47147ed953d1868",
        "limits_sha256": "e3992f4db34e78431d39bb43da164c492b88c0730e5593a6db3186957b489a81",
        "grades": {
            "source": src.URL,
            "source_sha256": src.SOURCE_HASH,
            "credit": (
                "Adapted from Xin Li et al. (2026), Beyond Teacher Assignment, per-question "
                "evaluation records. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. "
                "Converted to counts for correctness, cap hits and output tokens."
            ),
            "models": 80,
            "suites": list(spec.SUITES),
            "items": 1243,
            "draws": 80 * len(spec.CAPS) * sum(n * k for n, k in spec.SUITES.values()),
        },
        "math500": {
            "source_tree": transfer.SOURCE,
            "models": 12,
            "items": 500,
            "draws": 192000,
            "credit": "Same authors, source revision and license as grades. Numeric counts only.",
        },
        "openings": {"sources": links, "unique_replies": len(links) * 48 * 3 * 2 * 4},
        "sha256": {key: src.digest(folder / key) for key in (OPEN, RAW, TOKENS, transfer.MATH)},
    }


def verify(folder):
    obj = json.loads((folder / META).read_text())
    ref = metadata(folder, obj["openings"]["sources"])
    if src.digest(spec.ROOT / "limits.md") != ref["limits_sha256"]:
        raise ValueError("Diagnostic plan changed")
    if src.digest(spec.ROOT / "protocol.md") != spec.PLAN_HASH or ref != obj:
        raise ValueError("Input hash or plan changed")
    original = json.loads((earlier.OUT / "provenance.json").read_text())["models"]
    repeat = json.loads((later.OUT / "provenance.json").read_text())["members"]
    expected = {}
    for g, names in spec.LINES.items():
        for suffix in names:
            key = g + "_" + suffix
            entry = repeat["q" + key[1:]] if g.startswith("d") else original[key]
            expected[key] = entry["sha256"]
    if expected != ref["openings"]["sources"]:
        raise ValueError("Different historical opening runs")
    return ref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grades", type=Path, required=True, help="Clean DN-MOPD source checkout")
    p.add_argument("--runs", type=Path, required=True, help="Original private OpenBench run root")
    p.add_argument(
        "--out", type=Path, required=True, help="Empty output directory for numeric files"
    )
    args = p.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("Use a fresh directory for export")
    scores, names, tokens = source_arrays(args.grades)
    transfer.convert(args.grades, dest / transfer.MATH)
    earlier.compressed(dest / TOKENS, [*QUESTION[:3], *names], encode_tokens(tokens, names))
    earlier.compressed(dest / RAW, [*QUESTION, *names], encode_grades(scores, names))
    print("All published grade and cap counts validated", flush=True)
    rows, links = source_openings(args.runs)
    earlier.plain(dest / OPEN, KERNELS, rows)
    (dest / META).write_text(json.dumps(metadata(dest, links), sort_keys=True, indent=2) + "\n")
    verify(dest)
    print("Verified numerical inputs for", len(links), "sets of replies")


if __name__ == "__main__":
    main()
