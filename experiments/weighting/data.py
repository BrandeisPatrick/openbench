"""Validate the original public records and retain only paired differences in counts."""

import csv
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_HASH = "c467138b30c96082c8d2f14fb289c557b9ea4f17d249b8d0d91c6f2bc7d470c5"
SOURCE = "7a973203a765f6d54ec6e5457debd5015f90b667"
URL = "https://github.com/LiXin97/DN-MOPD/tree/" + SOURCE + "/reproduce"
SUITES = {
    "aime25": (30, 64),
    "aime26": (30, 64),
    "lcb_v5": (167, 6),
    "lcb_v6": (175, 6),
    "ifeval": (541, 16),
    "ifbench": (300, 16),
}
SIZES = ("2B", "4B", "9B")
CAPS = (16384, 8192)
NAMES = {
    "label42": "s_route",
    "dn42": "s_mdnorm",
    "label43": "ctl_observe_s43",
    "dn43": "ctl_dnorm_s43",
    "label44": "ctl_observe_s44",
    "dn44": "ctl_dnorm_s44",
    "rerun": "ctl_observe_s42",
    "fixed": "ctl_fix21q_s42",
    "frozen": "ctl_fixcal_s42",
    "math_only": "ctl_fixmath_s42",
    "if_only": "ctl_fixif_s42",
}
DIFFS = tuple(k for k in NAMES if not k.startswith("label"))
HEADER = ("cap", "suite", "size", "position", *DIFFS)
SCORES = "differences.csv.gz"
INFO = "provenance.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_names(size):
    return {
        k: f"q35_{size.lower()}_{v}"
        for k, v in NAMES.items()
        if size != "9B" or not k.endswith("_only")
    }


def cell(records, header, model):
    """Pair on stable question id and input hash. Return counts in source-independent order."""
    n, draws = SUITES[header["suite"]]
    values = {}
    for r in records:
        key = (r["id"], r["input_sha256"])
        scores = r["correct"]
        if (
            key in values
            or len(key[1]) != 64
            or r["n"] != draws
            or len(scores) != draws
            or set(scores) - {"0", "1"}
        ):
            raise ValueError("Corrupt or duplicate score")
        values[key] = scores.count("1")
    if (
        len(values) != n
        or header["problems"] != n
        or header["samples_per_problem"] != draws
        or abs(sum(values.values()) / (n * draws) - header["mean_pass1"]) > 1e-9
        or header["model_identity_sha256"] != model["model_identity_sha256"]
    ):
        raise ValueError("Released cell summary does not agree with records")
    return values


def read_source(repo):
    """Check all six suites even for checkpoints not used in the derived comparisons."""
    repo = repo.resolve()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    if git("rev-parse", "HEAD") != SOURCE or git("status", "--porcelain", "--", "reproduce"):
        raise ValueError("Use the unmodified pinned DN-MOPD checkout")
    data = repo / "reproduce/data"
    with (data / "models.csv").open(encoding="utf-8", newline="") as f:
        models = {r["model"]: r for r in csv.DictReader(f)}
    files = [data / "models.csv", data / "cells.jsonl"]
    out = {}
    keys = {}
    selected = set()
    for size in SIZES:
        for k, m in model_names(size).items():
            summary = models[m]
            seed = k[-2:] if k[-2:].isdigit() else "42"
            if (summary["size"], summary["updates"], summary["training_seed"]) != (
                size,
                "80",
                seed,
            ):
                raise ValueError("Bad checkpoint metadata")
            selected.add(m)
    if len(models) != 80 or len(selected) != 31:
        raise ValueError("Unexpected source roster")
    if len({models[m]["model_identity_sha256"] for m in selected}) != 31:
        raise ValueError("Duplicate checkpoint identity")
    seen = set()
    for line in (data / "cells.jsonl").read_text().splitlines():
        r = json.loads(line)
        m, s, c = r["model"], r["suite"], r["cap"]
        if c not in CAPS or (m, s, c) in seen:
            raise ValueError("Unexpected source cell")
        seen.add((m, s, c))
        file = data / "scores" / s / f"cap{c}" / (m + ".jsonl")
        files.append(file)
        records = cell(map(json.loads, file.read_text().splitlines()), r, models[m])
        order = sorted(records)
        if keys.setdefault(s, order) != order:
            raise ValueError("Question id or input hash mismatch")
        if m in selected:
            out[m, s, c] = np.array([records[i] for i in order], dtype=np.int64)
    if len(seen) != 960 or len({h for suite in keys.values() for _, h in suite}) != 1243:
        raise ValueError("Missing cell or duplicated question")
    hashes = {p.relative_to(data).as_posix(): digest(p) for p in files}
    manifest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if manifest != SOURCE_HASH:
        raise ValueError("Unexpected source records")
    return out, manifest


def provenance(folder, manifest):
    return {
        "source": URL,
        "revision": SOURCE,
        "source_files": 962,
        "source_sha256": manifest,
        "credit": "Xin Li et al. (2026), Beyond Teacher Assignment, DN-MOPD authors. "
        "Adapted per-question differences. https://creativecommons.org/licenses/by/4.0/",
        "protocol": digest(ROOT / "protocol.md"),
        "scores": digest(folder / SCORES),
        "models": {s: model_names(s) for s in SIZES},
        "questions": 1243,
        "checkpoints_used": 31,
        "caps": list(CAPS),
        "draws_in_selected_cells": 31 * len(CAPS) * sum(n * q for n, q in SUITES.values()),
    }


def derive(input_data):
    """All fixed controls use the same seed-42 Label comparator at their size."""
    for c in CAPS:
        for s, (n, _) in SUITES.items():
            for size in SIZES:
                models = model_names(size)
                columns = {}
                for k, m in models.items():
                    if k not in DIFFS:
                        continue
                    a = k[-2:] if k.startswith("dn") else "42"
                    ref = models["label" + a]
                    columns[k] = input_data[m, s, c] - input_data[ref, s, c]
                for i in range(n):
                    yield [c, s, size, i, *(columns[k][i] if k in columns else "" for k in DIFFS)]


def export(repo, folder):
    raw, sig = read_source(repo)
    folder.mkdir(parents=True, exist_ok=True)
    with (
        (folder / SCORES).open("wb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(derive(raw))
    info = provenance(folder, sig)
    (folder / INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print("Checked 960 published cells. Used 31 checkpoints at two caps on 1,243 questions.")


def load(folder):
    info = json.loads((folder / INFO).read_text())
    if info != provenance(folder, SOURCE_HASH):
        raise ValueError("Modified public inputs")
    result = {
        (c, s): np.full((3, len(DIFFS), n), np.nan) for c in CAPS for s, (n, _) in SUITES.items()
    }
    with gzip.open(folder / SCORES, "rt", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != list(HEADER):
            raise ValueError("Wrong data header")
        for c, s, size, i, *row in rows:
            n, draws = SUITES[s]
            k = SIZES.index(size)
            if not 0 <= int(i) < n or len(row) != len(DIFFS) or ((k == 2) and row[-2:] != ["", ""]):
                raise ValueError("Malformed row")
            count = len(DIFFS) - 2 * int(k == 2)
            x = result[int(c), s][k, :count, int(i)]
            if not np.isnan(x).all():
                raise ValueError("Duplicate row")
            z = np.array(row[:count], dtype=int)
            if np.any(np.abs(z) > draws):
                raise ValueError("Count outside allowed range")
            x[:] = 100 * z / draws
    for x in result.values():
        if not (np.isfinite(x[:2]).all() and np.isfinite(x[2, :-2]).all()):
            raise ValueError("Missing differences")
    return result
