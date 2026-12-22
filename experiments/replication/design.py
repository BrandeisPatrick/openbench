"""Locked comparison of ordinary and domain-normalized distillation on a fresh release."""

import csv
import json
import random
from functools import cache
from pathlib import Path

from experiments.evidence import run as core
from experiments.evidence.routing import design as original

ROOT = Path(__file__).resolve().parent
NAME = "dn-rewrite-v1"
PINS = json.loads((ROOT / "pins.json").read_text())
SIZES = ("q2", "q4", "q9")
TEACHERS = ("math", "code", "if")
STUDENTS = ("label80", "norm80", "label160", "norm160")
BASELINES = ("base", "mean", "sum")
ROLES = (*TEACHERS, *STUDENTS, *BASELINES)
ORDER = ("base", *TEACHERS, "label80", "norm80", "label160", "norm160", "mean", "sum")
MEMBERS = tuple(size + "_" + model for size in SIZES for model in ORDER)
PANELS = ("new", "repeat")
TOPICS = ("discrete", "rates", "geometry", "records")
N = {"new": 96, "repeat": 48}
FORMS = {"new": 4, "repeat": 2}
DRAWS = 4
LIMIT = 64
STOPS = [248044, 248046]
CHUNK = 1152
INPUT_IDS = {
    "new": "725b1fd32e142c6d9b3ea2a867ba916d49a53efd04e0b26c23856e3cb82f6fcd",
    "repeat": "dbe9f5929152a7aa07911bf814c4430bde391516c4d18e72e1d7ff9482c48922",
}
INSTRUCTIONS = (
    (
        "Find the answer to this exercise and explain the main steps of the calculation.",
        "Give a reusable Python function for this exercise. "
        "Pass the quantities as arguments instead of fixing them in the code.",
        "Adapt this exercise for a student handout. "
        "Include a short title and a clear question. Preserve the facts and leave the answer out.",
    ),
    (
        "Show how to solve this exercise and give the final result.",
        "Develop a general solution to this exercise in Python. "
        "Define a function that takes the relevant values as inputs.",
        "Express the exercise in exactly two sentences for a new reader. "
        "Retain all the facts. Do not include a solution or a heading.",
    ),
)
CONFIG = {
    "engine": {**core.ENGINE, "language_model_only": True},
    "sampling": {**core.SAMPLING, "max_tokens": LIMIT, "stop_token_ids": STOPS},
}
SEED = 20261222
RESAMPLES = 20000
WEIGHTS = {
    "mean": "arithmetic mean of the three teachers",
    "sum": "base plus sum of three teacher deltas",
}


@cache
def situations():
    with (ROOT / "situations.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if [r["topic"] for r in rows] != [k for k in TOPICS for _ in range(24)]:
        raise ValueError("Unexpected topic counts")
    items = tuple(r["situation"] for r in rows)
    seen = {text for p in original.PARTS for _, text in original.cases(p)}
    if len(set(items)) != 96 or seen.intersection(items) or any(not s.endswith("?") for s in items):
        raise ValueError("Missing or repeated situation")
    return items


@cache
def prompts(panel):
    if panel == "repeat":
        return original.prompts("test")
    if panel != "new":
        raise ValueError("Unknown panel")
    rows = []
    for i, case in enumerate(situations()):
        for task in range(3):
            for form in range(4):
                instruction = INSTRUCTIONS[form // 2][task]
                parts = [case, instruction] if form % 2 else [instruction, case]
                rows.extend((i, task, form, b, "\n\n".join(parts)) for b in range(DRAWS))
    return tuple(rows)


@cache
def order(panel):
    x = list(range(len(prompts(panel))))
    random.Random(SEED + PANELS.index(panel)).shuffle(x)
    return tuple(x)


def seed(m, panel, i):
    return 180_000_000 + MEMBERS.index(m) * 20_000 + PANELS.index(panel) * 10_000 + i


def source(m):
    size, role = m.split("_")
    return PINS[size + "_math" if role in WEIGHTS else m]


def identity(m):
    size, role = m.split("_")
    if role in WEIGHTS:
        records = {k: PINS[size + "_" + k]["revision"] for k in ("base", *TEACHERS)}
        return [
            "local/" + m,
            core.digest(
                dict(
                    algorithm=WEIGHTS[role], sources=records, output="BF16", intermediate="float32"
                )
            ),
        ]
    return [PINS[m]["id"], PINS[m]["revision"]]


def count():
    return len(MEMBERS) * sum(len(prompts(p)) for p in PANELS)


@cache
def plan():
    files = (
        "protocol.md",
        "pins.json",
        "situations.tsv",
        "design.py",
        "run.py",
        "models.py",
        "analysis.py",
        "aggregate.py",
        "../evidence/run.py",
        "../evidence/routing/design.py",
        "../evidence/routing/scenarios.tsv",
        "../evidence/routing/features.py",
        "../transfer/items.py",
        "../transfer/weights.py",
    )
    return dict(
        name=NAME,
        count=count(),
        sets={p: len(prompts(p)) for p in PANELS},
        order=list(MEMBERS),
        settings=CONFIG,
        seeds=SEED,
        resamples=RESAMPLES,
        models={m: identity(m) for m in MEMBERS},
        schedules={p: core.digest([(i, prompts(p)[i]) for i in order(p)]) for p in PANELS},
        files={k: core.file_hash(ROOT / k) for k in files},
    )
