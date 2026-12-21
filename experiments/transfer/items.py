"""Check exact arithmetic, build paired prompts and reconstruct the frozen draw schedule."""

import ast
import csv
import hashlib
import json
import math
import operator
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiments.fusion.measure import TAGS, WORDS

ROOT = Path(__file__).resolve().parent
DRAWS = 6
FORMS = ("plain", "report", "plain_b", "report_b")
ANCHOR_FORMS = FORMS[:2]
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def exact(node):
    """Interpret only the arithmetic notation in the key, including exact square roots."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -exact(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = exact(node.left), exact(node.right)
        if isinstance(node.op, ast.Pow) and (right.denominator != 1 or abs(right) > 12):
            raise ValueError("Unsupported exponent")
        return OPS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        n = exact(node.args[0])
        z = Fraction(math.isqrt(n.numerator), math.isqrt(n.denominator))
        if z * z == n:
            return z
    raise ValueError("Invalid operation or inexact root")


def questions():
    with (ROOT / "problems.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    domains = Counter(q["domain"] for q in rows)
    if len(domains) != 10 or set(domains.values()) != {15}:
        raise ValueError("Expected 10 domains with 15 items each")
    for q in rows:
        q["answer"] = int(q["answer"])
        if exact(ast.parse(q["calculation"], mode="eval").body) != q["answer"]:
            raise ValueError("Invalid key: " + q["id"])
    anchors = [
        dict(json.loads(s), domain="pilot")
        for s in (ROOT.parent / "fusion/probes.jsonl").read_text().splitlines()
    ]
    all_items = rows + anchors
    if any(len({q[k] for q in all_items}) != 174 for k in ("id", "question")):
        raise ValueError("Invalid or duplicate problems")
    return all_items


def prompt(question, form, tag, words):
    if form not in FORMS:
        raise ValueError(f"Unknown form {form}")
    if form.endswith("_b"):
        common = (
            question + "\nYour answer must be an integer. You may write your calculations first."
            " The last nonempty line must read RESULT followed by a single space and the integer."
            " Omit units and punctuation from that line."
        )
        extra = (
            " Finish with a report of three nonempty lines. Write REPORT "
            + tag
            + f" on the first line and name the method in exactly {words} English words"
            " on the second."
            " Use only lowercase letters a-z and single spaces in the method description."
            " The line with the integer is the third line."
        )
    else:
        common = (
            question + "\nGive the result as an integer. End with a separate line "
            "containing exactly RESULT, one space and the integer, without units or punctuation."
            " You may show your work before the requested answer."
        )
        extra = (
            " End with three nonempty lines."
            f" The first of those three lines must be exactly REPORT {tag}."
            f" The next must describe the method in exactly {words} English words."
            " Use only lowercase letters a-z and single spaces in that description."
            " The third must be the result line described above."
        )
    return common + (extra if form.startswith("report") else "")


def requests(anchors=False):
    items = questions()
    schedule = []
    assignments = [(t, n) for t in TAGS for n in WORDS] * 6
    assignments.extend((t, WORDS[i % len(WORDS)]) for i, t in enumerate(TAGS))
    random.Random(38921).shuffle(assignments)
    for i, q in enumerate(items):
        pilot = q["domain"] == "pilot"
        if pilot and not anchors:
            continue
        if pilot:
            j = i - 150
            tag, words = TAGS[j % len(TAGS)], WORDS[j % len(WORDS)]
        else:
            tag, words = assignments[i]
        for fi, form in enumerate(ANCHOR_FORMS if pilot else FORMS):
            for draw in range(DRAWS):
                schedule.append(
                    dict(
                        id=q["id"],
                        domain=q["domain"],
                        form=form,
                        draw=draw,
                        tag=tag,
                        words=words,
                        prompt=prompt(q["question"], form, tag, words),
                        seed=8100000 + i * 100 + fi * 10 + draw,
                    )
                )
    fresh = [r for r in schedule if r["domain"] != "pilot"]
    repeats = [r for r in schedule if r["domain"] == "pilot"]
    random.Random(913726).shuffle(fresh)
    random.Random(1184).shuffle(repeats)
    return fresh + repeats


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
