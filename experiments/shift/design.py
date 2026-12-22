"""Fixed items, order, release settings and costs. No network calls."""

import hashlib
import json
import random
from functools import cache
from pathlib import Path

from experiments.replication import design as bank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
RAW = ROOT.parents[1] / "runs" / "shift-v1"
SEED = 22122026
N_BOOT = 20_000
TASKS = ("solve", "code", "rewrite")
VERSIONS = ("45", "46", "47", "48", "5", "55")
OFF = ("48d", "5d")
MODELS = (*VERSIONS, *OFF)
IDS = {
    "45": "claude-opus-4-5-20251101",
    "46": "claude-opus-4-6",
    "47": "claude-opus-4-7",
    "48": "claude-opus-4-8",
    "5": "claude-opus-5",
    "55": "claude-opus-5-5",
}
CAP = 512
# Standard global Batch rates in half-microdollars per token (input, output).
RATES = {k: (4, 20) if k == "55" else (5, 25) for k in MODELS}
RESERVE_INPUT = 400
BUDGET = 55
PREFLIGHT = 4


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@cache
def layout():
    """For each topic use each possible position pair exactly six times."""
    rows = {}
    for t in range(4):
        cases = list(range(t * 24, (t + 1) * 24))
        random.Random(SEED + t).shuffle(cases)
        for pos, i in enumerate(cases):
            pair = (pos + t) % 4
            # Six controls per topic, six per position pair over all topics.
            rows[i] = (pair // 2, 2 + pair % 2, pos < 6, pos == 0)
    return tuple(rows[i] for i in range(96))


def selected(model, phase="all"):
    if model not in MODELS or phase not in ("pilot", "rest", "all"):
        raise ValueError("Unknown model or phase")
    return tuple(
        i
        for i, (_, _, control, pilot) in enumerate(layout())
        if (model not in OFF or control) and (phase == "all" or pilot == (phase == "pilot"))
    )


@cache
def prompt(case, task, wording):
    if case not in range(96) or task not in range(3) or wording not in (0, 1):
        raise ValueError("Invalid prompt index")
    form = layout()[case][wording]
    i, t, f, b, text = bank.prompts("new")[((case * 3 + task) * 4 + form) * 4]
    if (i, t, f, b) != (case, task, form, 0):
        raise ValueError("Mismatched problem bank")
    return text


def params(model, case, task, wording):
    if case not in selected(model):
        raise ValueError("Invalid allocation")
    return {
        "model": IDS[model.removesuffix("d")],
        "messages": [{"role": "user", "content": prompt(case, task, wording)}],
        "max_tokens": CAP,
        "thinking": {"type": "disabled" if model in (*OFF, "45") else "adaptive"},
        "output_config": {"effort": "low"},
    }


def indices(model, phase="all"):
    return tuple(
        (model, i, t, w, b)
        for i in selected(model, phase)
        for t in range(3)
        for w in range(2)
        for b in range(2)
    )


def key(model, i, t, w, b):
    return f"ob1-{model}-{i:02d}-{t}-{w}-{b}"


def schedule(phase):
    rows = [x for model in MODELS for x in indices(model, phase)]
    random.Random(SEED + 100 + ("pilot", "rest", "all").index(phase)).shuffle(rows)
    return rows


def request(row):
    return {"custom_id": key(*row), "params": params(*row[:-1])}


def half_micros(model, ni, no):
    if min(ni, no) < 0 or not all(type(v) is int for v in (ni, no)):
        raise ValueError("Invalid token count")
    a, b = RATES[model]
    return a * ni + b * no


def ceiling(rows, input_allowance=RESERVE_INPUT):
    return sum(half_micros(x[0], input_allowance, CAP) for x in rows) / 2_000_000


def plan():
    batches = {phase: schedule(phase) for phase in ("pilot", "rest")}
    plan = {
        "models": IDS,
        "layout": [list(x) for x in layout()],
        "cap": CAP,
        "n": {m: len(indices(m)) for m in MODELS},
        "sha256": {k: digest([request(x) for x in v]) for k, v in batches.items()},
        "reserved_usd": {k: ceiling(v) for k, v in batches.items()},
    }
    if sum(plan["reserved_usd"].values()) > BUDGET:
        raise ValueError("Cost limit")
    return plan


if __name__ == "__main__":
    result = plan()
    print(json.dumps({k: v for k, v in result.items() if k != "layout"}, indent=2))
