"""Optional, pinned replay of the authors' grading code on fixed candidate strings only."""

import argparse
import csv
import hashlib
import io
from functools import cache
from pathlib import Path

from .cases import examples

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "checker.csv"
REVISION = "f2460fffa9f1526eae580c8b54027c5b9da30408"
SOURCE = "verl/utils/reward_score/qwen_math_eval_toolkit/parser.py"
SHA = "ed2e5b5d368771e4016440ecc51f3ad7705cfbbec792c8a5a3f95aaeb5e13fcb"
HEADER = ("item", "candidate", "extracted", "program", "route")


def load_parser(path):
    """Use only the pinned, reviewed math subset. Omit upstream dataset and model imports."""
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != SHA:
        raise ValueError(f"Use {SOURCE} at {REVISION}")
    lines = b.decode().splitlines()
    # Arithmetic normalization and extraction only. No answer text is evaluated as code.
    parts = ["import re", "from word2number import w2n", *lines[10:352], *lines[498:571]]
    env = {}
    exec(compile("\n".join(parts), "<pinned extraction>", "exec"), env)
    return env["extract_answer"]


def is_number(s):
    try:
        float(s)
    except ValueError:
        return False
    return True


def route(gold, extracted, passed):
    return not passed and bool(extracted) and not (is_number(gold) and is_number(extracted))


def replay(path):
    from math_verify import parse, verify

    extract = load_parser(path)

    @cache
    def expression(x):
        return parse(r"\boxed{" + x + "}")

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    for r in examples():
        for name in ("simple", "alternative", "wrong"):
            raw = r"\boxed{" + getattr(r, name) + "}"
            value = extract(raw, data_name="math")
            passed = bool(verify(gold=expression(r.gold), target=expression(value)))
            writer.writerow((r.key, name, value, int(passed), int(route(r.gold, value, passed))))
    return out.getvalue()


def grades():
    with TABLE.open(newline="", encoding="utf-8") as f:
        c = csv.reader(f)
        if tuple(next(c)) != HEADER:
            raise ValueError("Unexpected grade header")
        decisions = {}
        for example in examples():
            for name in ("simple", "alternative", "wrong"):
                item, candidate, value, accepted, fallback = next(c)
                if (item, candidate) != (example.key, name) or accepted not in ("0", "1"):
                    raise ValueError("Missing or reordered grade")
                ok = bool(int(accepted))
                if str(int(route(example.gold, value, ok))) != fallback:
                    raise ValueError("Inconsistent routing gate")
                if (name == "simple" and not ok) or (name == "wrong" and ok):
                    raise ValueError("Unexpected reference or incorrect answer")
                if example.block == "word":
                    should_pass = name == "simple" or (name == "alternative" and example.side == 0)
                    if ok != should_pass or int(fallback) != (example.side and name != "simple"):
                        raise ValueError("Word pair fails the checker contrast")
                decisions[item, name] = (value, int(accepted), int(fallback))
        if next(c, None) is not None:
            raise ValueError("Unexpected extra grade")
    return decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path, help="Checked-out hkust-nlp/RL-Verifier-Robustness")
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    text = replay(args.upstream / SOURCE)
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as f:
            f.write(text)
    elif text != TABLE.read_text(encoding="utf-8"):
        raise ValueError("Program decisions differ")
    print("Replayed", len(text.splitlines()) - 1, "candidate grades.")
