"""Tasks, tokenizer invariants and response file contracts."""

import json
import os
import platform
from pathlib import Path

from . import design as d
from .grades import classify
from .items import bank

PROBLEMS = {p.uid: p for p in bank()}


def model_path(role):
    from huggingface_hub import snapshot_download

    pin = d.PINS[role]
    folder = Path(
        snapshot_download(
            repo_id=pin["id"],
            revision=pin["revision"],
            allow_patterns=list(pin["files"]),
            token=False,
            max_workers=3,
        )
    )
    if folder.name != pin["revision"]:
        raise ValueError("Unexpected checkpoint")
    for name, want in pin["files"].items():
        if d.file_hash(folder / name) != want:
            raise ValueError("File hash mismatch for " + name)
    return folder


def tokenizer(folder):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )


def chat(tok, text):
    tokens = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if not isinstance(tokens, list) or not tokens or not all(type(i) is int for i in tokens):
        raise ValueError("Unexpected chat tokenization")
    return tokens


def prompts(tok):
    if tok.eos_token_id != d.STOPS[0]:
        raise ValueError("Wrong parent tokenizer")
    return {
        (p.uid, form): chat(tok, p.prompt(form))
        for p in bank()
        for form in range(1 + int(bool(p.rewrite)))
    }


def tokenizer_manifest(parent, judge):
    from ..grader_calibration import CHOICE, request_rows

    seqs = prompts(parent)
    if len(set(map(tuple, seqs.values()))) != len(seqs):
        raise ValueError("Two cases have the same tokens")
    req = (
        (
            PROBLEMS[uid].question if form == 0 else PROBLEMS[uid].rewrite,
            PROBLEMS[uid].answer,
            r"\boxed{123}",
        )
        for uid, form in seqs
    )
    pairs = [seq for _, _, _, seq in request_rows(judge, req)]
    choices = {key: judge.encode(key, add_special_tokens=False) for key in CHOICE}
    if choices != {s: [i] for s, i in CHOICE.items()}:
        raise ValueError("Binary judge labels changed")
    return dict(
        n=len(seqs),
        parent=d.digest(list(seqs.values())),
        judge=d.digest(pairs),
        longest=max(map(len, seqs.values())),
        longest_example=max(map(len, pairs)),
        labels=choices,
    )


def check_tokenizers(parent, judge):
    actual = tokenizer_manifest(parent, judge)
    if actual != d.read(d.ROOT / "tokens.json"):
        raise ValueError("Actual tokenizer inputs differ from locked token IDs")
    return actual


def validate(row, wanted, graded=False):
    if [row[k] for k in ("id", "form", "draw", "seed")] != list(wanted):
        raise ValueError("Missing, duplicate or out-of-order draw")
    if row["stop"] not in ("stop", "length") or not isinstance(row["text"], str):
        raise ValueError("Failed response")
    if not (0 <= row["n"] <= d.CAP and 0 < row["in"] < d.MAX_LEN):
        raise ValueError("Unexpected token count")
    if row["stop"] == "length" and row["n"] != d.CAP:
        raise ValueError("Unexpected truncation")
    if "ids" in row and (
        len(row["ids"]) != row["n"]
        or not all(type(t) is int and 0 <= t < 151936 for t in row["ids"])
    ):
        raise ValueError("Cached answer IDs disagree")
    if graded:
        m, c, v = classify(row["text"], PROBLEMS[row["id"]].answer)
        if (m, c, v) != (row["m"], row["c"], row["v"]) or row["j"] not in (0, 1):
            raise ValueError("Unresolved or inconsistent grades")
        from ..grader_calibration import decision

        score = decision(row["parts"])
        if (
            row["margin"] != score["margin"]
            or row["judge_in"] != score["judge_in"]
            or row["j"] != int(score["margin"] > row.get("cutoff", 0.0))
        ):
            raise ValueError("Inconsistent paired judgments")
    return row


def rows(path, schedule, graded=False):
    with Path(path).open(encoding="utf-8") as f:
        for line, wanted in zip(f, schedule, strict=True):
            yield validate(json.loads(line), wanted, graded)


def rowpath(root, name, graded=False):
    return root / ("grades" if graded else "answers") / (name + ".jsonl")


def metadata(path):
    return path.with_suffix(".meta.json")


def verify(root, name, schedule, graded=False):
    path = rowpath(root, name, graded)
    meta = d.read(metadata(path))
    if meta["plan"] != d.digest(d.read(root / "plan.json")) or meta["schedule"] != d.digest(
        schedule
    ):
        raise ValueError("Mismatched schedule or experiment")
    if meta["sha256"] != d.file_hash(path) or (
        graded and meta["source"] != d.file_hash(rowpath(root, name))
    ):
        raise ValueError("Changed response file")
    verified = list(rows(path, schedule, graded))
    if graded:
        from ..grader_calibration import CASES
        from ..grader_check import CUTOFF

        cutoff = 0.0 if name in CASES else CUTOFF
        if any(x.get("cutoff", 0.0) != cutoff for x in verified):
            raise ValueError("Unexpected grading threshold")
    return verified


def record(root, name, schedule, graded, producer, extra):
    """A complete file has an integrity receipt. A partial batch is never scored."""
    path = rowpath(root, name, graded)
    path.parent.mkdir(parents=True, exist_ok=True)
    if metadata(path).exists():
        verify(root, name, schedule, graded)
        if any(d.read(metadata(path))[k] != v for k, v in extra.items()):
            raise ValueError("Runtime or source mismatch on resume")
        return
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as f:
        for row, job in zip(producer(), schedule, strict=True):
            f.write(d.canonical(validate(row, job, graded)) + "\n")
    os.replace(tmp, path)
    m = dict(
        python=platform.python_version(),
        sha256=d.file_hash(path),
        schedule=d.digest(schedule),
        plan=d.digest(d.read(root / "plan.json")),
        count=len(schedule),
        **extra,
    )
    if graded:
        m["source"] = d.file_hash(rowpath(root, name))
    d.save(metadata(path), m)
    verify(root, name, schedule, graded)
