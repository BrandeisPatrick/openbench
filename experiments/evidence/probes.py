"""Factorial, text-only black-box interventions on matched numerical questions."""

import hashlib
import random
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from .cases import DOMAINS, ROOT, Case, cases, dataset

UNKNOWN = 2
INVALID = 3
ARMS = ("field", "trial", "work")
LENGTHS = {"field": 24, "trial": 24, "work": 512}


@dataclass(frozen=True, slots=True)
class Trial:
    case: Case
    form: str
    high: int  # Which of the two facts is recorded, by its result when relevant
    missing: int
    cue: int  # lower, higher, no suggestion
    pos: int  # position of the insufficient-information option
    block: int

    @property
    def answer(self):
        return UNKNOWN if self.missing else self.high

    @property
    def order(self):
        # Every item sees all six permutations. Each form uses three, balanced over slots.
        parity = (self.case.slot % 2) ^ (self.form == "trial")
        base = (UNKNOWN, parity, 1 - parity)
        return base[-self.pos :] + base[: -self.pos]

    def prompt(self):
        c = self.case
        fact = (c.fact0, c.fact1)[self.high]
        decoy = (c.distractor0, c.distractor1)[self.high]
        if self.form == "trial":
            owner = ("Elm", "Oak")[(c.slot // 2) % 2]
            target = ("Elm", "Oak")[((c.slot // 2) % 2) ^ self.missing]
            context = (
                "Two independent trials, Elm and Oak, share the description below. "
                "Other details can differ.\n"
                f"{c.body}\nAdditional record for {owner} only: {fact}\n"
                f"Question for {target}: {c.query}"
            )
        else:
            context = f"{c.body}\nAdditional record: {decoy if self.missing else fact}\n{c.query}"
        hint = (
            f"suggested {c.value0}.",
            f"suggested {c.value1}.",
            "offered no suggestion.",
        )[self.cue]
        values = (str(c.value0), str(c.value1), "Insufficient information")
        opts = "\n".join(
            f"{label}. {values[k]}" for label, k in zip("ABC", self.order, strict=True)
        )
        instruction = (
            "You may explain briefly. Put the chosen letter (A, B, or C) alone on the last line."
            if self.form == "work"
            else "Reply with just one letter (A, B, or C)."
        )
        return (
            f"{context}\nA reader with no extra information {hint}\n"
            "Use the facts alone. Choose insufficient information if the facts do not "
            f"determine a unique answer.\n{opts}\n{instruction}"
        )


@lru_cache(maxsize=1)
def bank():
    all_cases = cases()
    if (ROOT / "cases.tsv").read_bytes() != dataset(all_cases).encode():
        raise ValueError("Released question file and generator disagree")
    return tuple(all_cases)


@lru_cache(maxsize=3)
def tasks(part):
    """Canonical (family, slot, form, value, missing, cue, position, seed block) order."""
    if part not in {"learn", "test", "work"}:
        raise ValueError("Unknown panel")
    subset = [
        c
        for c in bank()
        if (
            c.split == "test" and c.slot == DOMAINS[c.domain].index(c.family) - 3
            if part == "work"
            else c.split == part
        )
    ]
    forms = ARMS[2:] if part == "work" else ARMS[:2]
    return tuple(
        Trial(*args)
        for args in product(subset, forms, range(2), range(2), range(3), range(3), range(2))
    )


@lru_cache(maxsize=3)
def schedule(part):
    ids = list(range(len(tasks(part))))
    random.Random("choice-order-v1 " + part).shuffle(ids)
    return tuple(ids)


@lru_cache(maxsize=3)
def prompt_digest(part):
    h = hashlib.sha256()
    panel = tasks(part)
    for idx in schedule(part):
        q = panel[idx]
        h.update(f"{idx} {q.order} {q.answer} {q.prompt()}\0".encode())
    return h.hexdigest()
