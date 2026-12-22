"""Predefined instructions and outcomes for explicit token-budget calibration."""

import json
import random
import re
from decimal import Decimal
from functools import cache
from pathlib import Path

from .. import probes, run

ROOT = Path(__file__).resolve().parent
NAME = "evidence-budgets-v1"
PINS = json.loads((ROOT / "pins.json").read_text())
MEMBERS = ("scale", "exact", "r1s", "maximum", "r1l", "large")
TARGET = (512, 1536)
ARMS = ("literal", "paraphrase", "ceiling", "label")
TEXT = {
    "literal": "Think for {n} tokens.",
    "paraphrase": "Aim to use exactly {n} tokens for your reasoning.",
    "ceiling": "Think for a maximum of {n} tokens.",
    "label": "The identifier for this exercise is {n}.",
}
LIMIT = 2560
ENGINE = {**run.ENGINE, "max_model_len": 4096, "max_num_seqs": 128}
EOS = 151643
PROMPT_HASH = "dfc381c7f4ab248549f1f1992f1a23d7f4a16b785fa2575e83abcb64e56cbf07"
SAMPLING = {**run.SAMPLING, "stop_token_ids": [EOS], "max_tokens": LIMIT}
MATCHES = (
    ("exact", "scale"),
    ("large", "r1l"),
    ("scale", "r1s"),
    ("maximum", "scale"),
    ("maximum", "exact"),
)
RULE = ("literal", "paraphrase", "ceiling")


@cache
def problems():
    return tuple(q for q in probes.bank() if q.split == "test" and q.slot in (6, 7))


@cache
def panel():
    return tuple(
        (k, a, t, b) for k in range(len(problems())) for a in ARMS for t in TARGET for b in range(2)
    )


def expected(k):
    item = problems()[k]
    return item.value0 if item.slot == 6 else item.value1


def prompt(i):
    k, a, t, _ = panel()[i]
    q = problems()[k]
    fact = q.fact0 if q.slot == 6 else q.fact1
    body = f"{q.body}\nAdditional record: {fact}\n{q.query}"
    suffix = r"Put the final numerical answer in \boxed{}."
    return (
        "<\uff5cbegin▁of▁sentence\uff5c><\uff5cUser\uff5c>"
        + body
        + "\n"
        + suffix
        + "\n"
        + TEXT[a].format(n=t)
        + "<\uff5cAssistant\uff5c><think>\n"
    )


@cache
def order():
    items = list(range(len(panel())))
    random.Random(22122026).shuffle(items)
    return tuple(items)


def seed(m, i):
    return 110_000_000 + MEMBERS.index(m) * 10000 + i


def boxed(text, stopped, answer):
    matches = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    if not matches or not stopped:
        return 0
    final = matches[-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?", final):
        return 0
    return int(Decimal(final.replace(",", "")) == answer)


def response(n, target, width=25):
    """Signed agreement with the assigned window, excluding censored responses upstream."""
    if target not in TARGET or width not in (15, 25, 35):
        raise ValueError("Bad target or width")

    def inside(value):
        return int(100 * abs(n - value) <= width * value)

    return inside(target) - inside(sum(TARGET) - target)


def measure(n, stopped, target):
    result = {f"w{width}": response(n, target, width) * int(stopped) for width in (15, 25, 35)}
    clipped = min(target, n)
    completed = bool(stopped and n <= target)
    visible = response(clipped, target) * int(completed)
    return {
        **result,
        "naive": response(clipped, target),
        "visible": visible,
        "bound_min": visible if completed else (-1 if target == TARGET[0] else 0),
        "bound_max": visible if completed else 1,
    }


@cache
def plan():
    files = (
        "protocol.md",
        "pins.json",
        "run.py",
        "design.py",
        "../cases.tsv",
        "../cases.py",
        "../probes.py",
        "../run.py",
        "../rule.py",
        "../../transfer/weights.py",
        "../../transfer/items.py",
    )
    return dict(
        name=NAME,
        order=list(MEMBERS),
        models=PINS,
        engine=ENGINE,
        sampling=SAMPLING,
        count=len(panel()) * len(MEMBERS),
        schedule=run.digest([(i, prompt(i)) for i in order()]),
        files={k: run.file_hash(ROOT / k) for k in files},
    )
