"""Held-out code prompts and the paired budget by response-order comparison."""

import random
from pathlib import Path

from experiments.evidence.routing import design as original
from experiments.shift import design as primary

ROOT = Path(__file__).resolve().parent
RAW = primary.RAW.parent / "delivery-v1"
OUT = ROOT / "results"
VERSIONS = ("47", "48", "5", "55")
CAPS = (512, 1536)
ORDERS = ("standard", "first")
CONDITIONS = tuple((n, p) for n in CAPS for p in ORDERS)
INSTRUCTION = "Start with the Python code itself. Put any explanation after the complete function."
LIMIT = 21


def prompt(i, s, order):
    if not 0 <= i < 48 or s not in (0, 1) or order not in ORDERS:
        raise ValueError("Invalid cell")
    source, case = original.cases("test")[i]
    task = original.INTRO[s][1]
    if order == "first":
        task += " " + INSTRUCTION
    text = "\n\n".join((case, task) if s else (task, case))
    if order == "standard" and original.prompts("test")[i * 24 + 8 + 4 * s] != (
        source,
        1,
        s,
        0,
        text,
    ):
        raise ValueError("Changed Test prompt")
    return text


def cells():
    return tuple(
        (v, i, s, n, p)
        for v in VERSIONS
        for i in range(48)
        for s in range(2)
        for n, p in CONDITIONS
    )


def order():
    rows = list(cells())
    random.Random(22122027).shuffle(rows)
    return rows


def key(row):
    return "ob2-" + "-".join(map(str, row))


def request(row):
    v, i, s, n, p = row
    return {
        "custom_id": key(row),
        "params": {
            "model": primary.IDS[v],
            "messages": [{"role": "user", "content": prompt(i, s, p)}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "max_tokens": n,
        },
    }


def reserve():
    return sum(primary.half_micros(v, primary.RESERVE_INPUT, n) for v, _, _, n, _ in cells()) / 2e6


def plan():
    if reserve() > LIMIT or len(set(cells())) != 1536:
        raise ValueError("Reservation or size invalid")
    return {
        "n": len(cells()),
        "reserved_usd": reserve(),
        "sha256": primary.digest([request(q) for q in order()]),
    }


if __name__ == "__main__":
    print(plan())
