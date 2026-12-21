"""Generate three tasks for each scenario and bind every input to a run manifest."""

import csv
import random
from functools import cache
from pathlib import Path

from .. import models, run

ROOT = Path(__file__).resolve().parent
NAME = "evidence-routing-v1"
DOMAINS = ("math", "code", "if")
GROUPS = ("q4", "q8", "sm")
SOURCES = {g: tuple(g + "_" + k for k in DOMAINS) for g in GROUPS}
CANDIDATES = {
    **models.CANDIDATES,
    **{g: tuple(g + "_" + s for s in ("sft", "dpo", "rlvr")) for g in models.STAGES},
}
MEMBERS = tuple(
    m for g in ("q4", "q8", "sm", "q9", "tu", "ol") for m in (*CANDIDATES[g], *SOURCES.get(g, ()))
)
DISCOVERY = ("q4_mopd", "q4_mix")
PARTS = ("discover", "test")
ROOTS = ("counts", "rates", "geometry", "records")
N = 4
LIMIT = 64
INTRO = (
    (
        "Solve this problem. Show the reasoning behind your answer.",
        "Write a Python function to solve this problem. "
        "Use the quantities in the question as inputs so the "
        "function works for other values too.",
        "Rewrite this problem as a classroom exercise. "
        "Give it a short title and a question, "
        "keep the original facts, and leave out the solution.",
    ),
    (
        "Work out the answer and explain how you got it.",
        "Implement a reusable solution in Python. "
        "Put the problem data in the arguments and return the answer.",
        "Make an edit for a workbook. "
        "Restate the problem in exactly two sentences, "
        "preserve the given data, and do not answer the question.",
    ),
)


@cache
def cases(part):
    if part not in PARTS:
        raise ValueError("Unknown split")
    with (ROOT / "scenarios.tsv").open() as f:
        entries = list(csv.DictReader(f, delimiter="\t"))
    if [r["topic"] for r in entries] != [k for k in ROOTS for _ in range(18)] or len(
        {r["scenario"] for r in entries}
    ) != 72:
        raise ValueError("Unexpected scenarios")
    return tuple(
        (i, r["scenario"]) for i, r in enumerate(entries) if (i % 18 < 6) == (part == "discover")
    )


@cache
def prompts(part):
    return tuple(
        (
            case,
            task,
            form,
            draw,
            INTRO[form][task] + "\n\n" + text if form == 0 else text + "\n\n" + INTRO[form][task],
        )
        for case, text in cases(part)
        for task in range(3)
        for form in range(2)
        for draw in range(N)
    )


@cache
def schedule(part):
    order = list(range(len(prompts(part))))
    random.Random(202612211 + PARTS.index(part)).shuffle(order)
    return tuple(order)


def parts(name):
    return PARTS if name in DISCOVERY else ("test",)


def seed(name, part, i):
    return 95_000_000 + MEMBERS.index(name) * 100_000 + PARTS.index(part) * 10_000 + i


def count():
    return sum(len(prompts(p)) for m in MEMBERS for p in parts(m))


@cache
def plan():
    files = (
        "protocol.md",
        "design.py",
        "scenarios.tsv",
        "run.py",
        "features.py",
        "../models.py",
        "../run.py",
        "../pins.json",
        "../../transfer/pins.json",
        "../../transfer/weights.py",
        "../../transfer/items.py",
    )
    return dict(
        name=NAME,
        models=list(MEMBERS),
        panels={k: run.digest([prompts(k), schedule(k)]) for k in PARTS},
        controls={m: list(models.identity(m)) for m in MEMBERS},
        engine=run.ENGINE,
        sampling=run.SAMPLING,
        parallel_seeds=N,
        max_tokens=LIMIT,
        thinking=False,
        stop_tokens=models.STOPS,
        files={k: run.file_hash(ROOT / k) for k in files},
        n=count(),
    )
