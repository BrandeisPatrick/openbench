"""Reduce the private Opus math archive to grade and eligibility flags locally."""

import argparse
import json
import re
from functools import cache
from pathlib import Path

from . import answers, checker
from .collect import encode
from .design import ROOT, box, file_hash

SOURCE_A = ROOT.parent / "shift/results/opus_inputs.json"
SOURCE_B = ROOT.parent / "confirm/results/inputs.json"
HEADER = (
    "panel",
    "model",
    "case",
    "wording",
    "draw",
    "cap",
    "empty",
    "numeric",
    "passed",
    "plain",
    "boxed",
    "unresolved",
    "used_box",
)


def original(folder):
    from experiments.confirm import design as b
    from experiments.confirm import run
    from experiments.shift import batch
    from experiments.shift import design as a

    meta = json.loads(SOURCE_A.read_text())["acquisition"]
    for phase in batch.PHASES:
        root = folder / "shift-v1"
        if file_hash(batch.path(root, phase, "answers")) != meta[phase]["sha256"]:
            raise ValueError("Initial archive changed")
        archive = batch.read(root, phase)
        if batch.quality(archive, phase)["errors"]:
            raise ValueError("Missing result")
        for model, case, t, w, d in a.schedule(phase):
            if t == 0:
                yield ("initial", model, case, w, d), archive[a.key(model, case, t, w, d)]
    ref = json.loads(SOURCE_B.read_text())["acquisition"]
    for part in range(4):
        rows, proof = run.load(part, folder / "confirm-v1")
        if proof != ref[part]:
            raise ValueError("Matched archive changed")
        for cell in b.cells(part):
            model, i, t, w, d, _s = cell
            if t == 0:
                yield ("matched", model, i, w, d), rows[b.key(cell)]


def normalized(text, extract):
    model_output = re.sub(
        r"^.*?<\|im_start\|>assistant", "<|im_start|>assistant", text, count=1, flags=re.DOTALL
    )
    for stop in ("</s>", "<|im_end|>", "<|endoftext|>", "[END]"):
        if stop in model_output:
            model_output = model_output.split(stop)[0].strip()
    return extract(model_output, data_name="math")


def inputs(archives, parser):
    extract = checker.load_parser(parser)
    keys = answers.keys()
    for k, obs in original(archives):
        yield k, keys[k[0]][k[2]], normalized(obs["text"], extract), obs


def wrap(s):
    return s if r"\boxed" in s else box(s)


def safe_fragment(s):
    """Avoid treating long fragments of prose or arbitrary code as math expressions."""
    return (
        len(s) <= 240
        and not re.search(
            r"(__|[\x00-\x1f\x60\x22']|[A-Za-z_]\.[A-Za-z_]|[A-Za-z_]+\(|import|exec|eval|os\.|system|open\(|read\()",
            s,
            re.I,
        )
        and s.count("^") <= 6
        and s.count("**") <= 6
    )


@cache
def compare(gold, value):
    from math_verify import parse, verify

    if not value:
        return 0, 0
    if not safe_fragment(value):
        return 0, 1
    try:
        g = wrap(gold)
        if g != wrap(box(gold)):
            raise ValueError("Gold normalization changed")
        target = parse(wrap(value))
        valid = bool(verify(gold=parse(g), target=target))
        return int(valid), int(not target)
    except Exception:
        return 0, 1


def score(row):
    key, gold, s, meta = row
    numeric = checker.is_number(s)
    passed, unresolved = compare(gold, s)
    plain = checker.route(gold, s, passed)
    formatted = checker.route(box(gold), s, passed)
    flags = (
        meta["stop"] == "max_tokens",
        not s,
        numeric,
        passed,
        plain,
        formatted,
        unresolved,
        bool(re.search(r"\\boxed\{", meta["text"])),
    )
    return (*key, *map(int, flags))


def calculate(archives, parser):
    records = sorted(map(score, inputs(archives, parser)))
    if len(records) != 4032:
        raise ValueError("Wrong number of responses")
    return encode(HEADER, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("upstream", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    table = calculate(args.runs, args.upstream / checker.SOURCE)
    if args.export:
        with args.export.open("xb") as out:
            out.write(table)
    elif table != (ROOT / "opus_flags.csv").read_bytes():
        raise ValueError("Changed archive reduction")
    print("Verified all 4,032 archived Opus math replies.")
