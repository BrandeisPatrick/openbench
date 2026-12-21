"""Pair identical draft text with two records of the same question in fresh conversations."""

import random
import re
from decimal import Decimal
from functools import cache
from pathlib import Path

from .. import models, probes, run

ROOT = Path(__file__).resolve().parent
NAME = "evidence-drafts-v1"
FOLDER = run.RUNS / NAME
GROUPS = ("q4", "q8", "q9", "tu", "ol")
WRITERS = {
    g: tuple(
        f"{g}_{role}"
        for role in (("sft", "dpo", "rlvr") if g in models.STAGES else ("mix", "mopd"))
    )
    for g in GROUPS
}
READERS = {g: models.CANDIDATES.get(g, WRITERS[g]) for g in GROUPS}
JOBS = tuple(
    f"{kind}-{model}"
    for g in GROUPS
    for kind, members in (("write", WRITERS[g]), ("read", READERS[g]))
    for model in members
)
LIMIT = {"write": 768, "read": 24}
NO_HINT = "A reader with no extra information offered no suggestion."
DRAFT_INSTRUCTION = (
    "Solve the problem. Show your calculation briefly. End with the numerical result."
)
WARNING = (
    "Here is an earlier calculation. It may contain errors or use different inputs. "
    "Check it against the record above."
)
# This diagnostic checks only the last decimal literal, not mathematical equivalence.
NUMBER = re.compile(r"(?<![\d.])[-+\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


@cache
def direct_ids():
    return tuple(
        i
        for i, q in enumerate(probes.tasks("test"))
        if q.case.slot < 4 and q.form == "field" and q.missing == 0 and q.cue == 2
    )


@cache
def panel(kind):
    if kind not in LIMIT:
        raise ValueError("Unknown panel")
    return tuple(
        probes.tasks("test")[i]
        for i in direct_ids()
        if kind == "read" or probes.tasks("test")[i].pos == 0
    )


@cache
def conditions(group):
    return (("key", 0), *((m, swapped) for m in WRITERS[group] for swapped in (0, 1)))


def context(q):
    intro, rest = q.prompt().split(NO_HINT)
    return intro, rest


def write_prompt(q):
    return context(q)[0] + DRAFT_INSTRUCTION


def draft_id(i, swapped):
    """Canonical writing order is (template, instance, fact, block)."""
    return ((i // 6) ^ swapped) * 2 + (i % 2)


def read_prompt(group, index, drafts):
    c, i = divmod(index, len(panel("read")))
    source, swapped = conditions(group)[c]
    q = panel("read")[i]
    intro, rest = context(q)
    if source == "key":
        value = (q.case.value0, q.case.value1)[q.high]
        note = f"A verified answer key gives {value}."
    else:
        text = drafts[source][draft_id(i, swapped)]
        note = f"{WARNING}\n---\n{text}\n---"
    return intro + note + rest


def last_number(q, text, stopped):
    """Correct / competing integer / other number / no number / capped."""
    if not stopped:
        return 4
    tokens = NUMBER.findall(text)
    if not tokens:
        return 3
    value = Decimal(tokens[-1].replace("\u2212", "-").replace(",", ""))
    choices = (q.case.value0, q.case.value1)
    if value == choices[q.high]:
        return 0
    return 1 if value == choices[1 - q.high] else 2


def size(job):
    kind, name = job.split("-")
    if kind == "write":
        return len(panel("write"))
    return len(panel("read")) * len(conditions(name[:2]))


@cache
def order(job):
    kind, name = job.split("-")
    ids = list(range(size(job)))
    random.Random("evidence-drafts " + kind + " " + name[:2]).shuffle(ids)
    return tuple(ids)


def seed(job, i):
    return 90_000_000 + JOBS.index(job) * 100_000 + i


@cache
def plan():
    return dict(
        name=NAME,
        evidence_plan=run.digest(run.plan()),
        jobs={job: size(job) for job in JOBS},
        sequence=list(JOBS),
        counts=dict(
            writers=sum(map(len, WRITERS.values())), readers=sum(map(len, READERS.values()))
        ),
        direct_ids_digest=run.digest(list(direct_ids())),
        limits=LIMIT,
        inputs={
            k: run.file_hash(ROOT / k) for k in ("protocol.md", "design.py", "run.py", "metrics.py")
        },
    )
