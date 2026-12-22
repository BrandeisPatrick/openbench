"""Offline plan for a fixed replication. No network or credential access."""

import csv
import hashlib
import random
from functools import cache
from pathlib import Path

from experiments.replication import design as bank
from experiments.shift import design as original

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
RAW = ROOT.parents[1] / "runs" / "confirm-v1"
VERSIONS = ("47", "48", "5", "55")
SEED = 2026122201
CAP = 512
INPUT = 400
LIMIT = 27.20
SIZES = (48, 24, 16, 8)
BANK = "3b42e6e0edeb95db51f87fe327a06b01e5c504e15c46d74c0544de60d82eabbe"


@cache
def situations():
    file = ROOT / "situations.tsv"
    if hashlib.sha256(file.read_bytes()).hexdigest() != BANK:
        raise ValueError("Problem bank changed")
    with file.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [r["topic"] for r in rows] != [t for t in bank.TOPICS for _ in range(24)]:
        raise ValueError("Unbalanced topics")
    texts = tuple(r["situation"] for r in rows)
    old = set(bank.situations())
    old.update(t for p in bank.original.PARTS for _, t in bank.original.cases(p))
    if len(set(texts) - old) != 96 or any(t.count("?") != 1 or not t.endswith("?") for t in texts):
        raise ValueError("Repeated or malformed item")
    return texts


@cache
def layout():
    """Assign the original position-pair design within each topic before scheduling."""
    result = {}
    for topic in range(4):
        cases = list(range(24 * topic, 24 * topic + 24))
        random.Random(SEED + topic).shuffle(cases)
        for j, i in enumerate(cases):
            pair = (j + topic) % 4
            part = next(k for k in range(4) if j < sum(SIZES[: k + 1]) // 4)
            result[i] = (pair // 2, pair % 2, part)
    return tuple(result[i] for i in range(96))


def cases(part):
    if part not in range(4):
        raise ValueError("Unknown batch")
    return tuple(i for i, row in enumerate(layout()) if row[2] == part)


def cells(part):
    return tuple(
        (m, i, t, s, b, flip)
        for i in cases(part)
        for m in VERSIONS
        for t in range(3)
        for s in range(2)
        for b in range(2)
        for flip in range(2 if t == 1 else 1)
    )


def order(part):
    rows = list(cells(part))
    random.Random(SEED + 100 + part).shuffle(rows)
    return rows


def key(cell):
    return "ob3-" + "-".join(map(str, cell))


@cache
def prompt(i, t, s, flip):
    if (
        i not in range(96)
        or t not in range(3)
        or s not in (0, 1)
        or flip not in range(2 if t == 1 else 1)
    ):
        raise ValueError("Invalid prompt")
    item = situations()[i]
    instruction = bank.INSTRUCTIONS[s][t]
    after = layout()[i][s] ^ flip
    return "\n\n".join((item, instruction) if after else (instruction, item))


def request(cell):
    m, i, t, s, _b, flip = cell
    return {
        "custom_id": key(cell),
        "params": {
            "model": original.IDS[m],
            "messages": [{"role": "user", "content": prompt(i, t, s, flip)}],
            "max_tokens": CAP,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
        },
    }


def plan(part):
    rows = order(part)
    if len(rows) != SIZES[part] * 64 or len({key(r) for r in rows}) != len(rows):
        raise ValueError("Incorrect design")
    return {
        "batch": part,
        "n": len(rows),
        "situations": len(cases(part)),
        "sha256": original.digest([request(row) for row in rows]),
        "reserve_usd": sum(original.half_micros(r[0], INPUT, CAP) for r in rows) / 2e6,
    }


def manifest():
    return {
        "situations": BANK,
        "positions": [list(row) for row in layout()],
        "models": {v: original.IDS[v] for v in VERSIONS},
        "batches": [plan(p) for p in range(4)],
    }


if __name__ == "__main__":
    print(manifest()["batches"])
