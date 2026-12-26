"""Cell definitions, seed allocation and durable artifacts."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from .items import bank, items

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "pins.json").read_text())
PROCEDURES = ("weighted", "dpo")
RULES = ("program", "rescue", "bonus")
CELLS = tuple((p, r) for p in PROCEDURES for r in RULES)
SEEDS = (20261226, 20261227)
TRAIN_DRAWS = 8
CAP = 192
STOPS = (151645, 151643)
TEMP = 0.8
SHIFT = 1.1
RANK = 16
ALPHA = 32
LR = 5e-5
BETA = 0.1
PROMPTS_PER_STEP = 4
DEV_DRAWS = 16
ANCHOR_DRAWS = 32
TWIN_DRAWS = 16
MAX_LEN = 2048
CHUNK = 384
INSTRUCTION = "short"
RUN = "factorial-v2"
CHECKS = ("reference", "temperature", "rerank")
ENGINE = dict(
    tensor_parallel_size=1,
    dtype="bfloat16",
    enforce_eager=True,
    generation_config="vllm",
    max_model_len=MAX_LEN,
    max_num_seqs=128,
    max_num_batched_tokens=8192,
    enable_prefix_caching=False,
    trust_remote_code=False,
    gpu_memory_utilization=0.84,
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    """Never replace a complete result by different data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Locked output differs: {path.name}")
        return
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(canonical(data) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def schedule(piece, slot=0):
    """One seed per independent generation, irrespective of batch order."""
    if piece == "train":
        split, forms, k = "train", ((0, TRAIN_DRAWS),), 1
    elif piece == "dev":
        split, forms, k = "dev", ((0, DEV_DRAWS), (1, DEV_DRAWS)), 0
    elif piece in ("reference", "temperature", "rerank", "model"):
        split = "test"
        factor = 4 if piece == "rerank" else 1
        forms = ((0, factor * ANCHOR_DRAWS), (1, factor * TWIN_DRAWS))
        k = {"reference": 2, "temperature": 3, "rerank": 4, "model": 5 + slot}[piece]
    else:
        raise ValueError("Unknown schedule")
    if not 0 <= slot < 12 or (slot and piece != "model"):
        raise ValueError("Invalid slot")
    out = []
    for p in items(split):
        for form, n in forms:
            for draw in range(n):
                out.append((p.uid, form, draw, 420_000_000 + 100_000 * k + len(out)))
    return out


def plan():
    from ..grader_check import CUTOFF

    tests = len(schedule("model"))
    pieces = {key: len(schedule(key)) for key in ("dev", "train", *CHECKS)}
    src = [
        *sorted(ROOT.glob("*.py")),
        ROOT / "tokens.json",
        ROOT.parent / "grader_calibration.py",
        ROOT.parent / "grader_check.py",
        ROOT.parent / "probe" / "conditional.py",
    ]
    return dict(
        experiment=RUN,
        model_pins=PINS,
        instruction=INSTRUCTION,
        judge_cutoff=CUTOFF,
        methods=list(PROCEDURES),
        rules=list(RULES),
        fit_seeds=list(SEEDS),
        cells=len(CELLS),
        fits=len(SEEDS) * len(CELLS),
        problems=digest([asdict(t) for t in bank()]),
        files={str(p.relative_to(ROOT.parent)): file_hash(p) for p in src},
        prompts={s: len(items(s)) for s in ("train", "dev", "test", "reserve")},
        generation=dict(
            cap=CAP,
            temperature=TEMP,
            changed_temperature=SHIFT,
            top_p=1.0,
            dev=DEV_DRAWS,
            train=TRAIN_DRAWS,
            anchor=ANCHOR_DRAWS,
            twin=TWIN_DRAWS,
            engine=ENGINE,
            stop_token_ids=list(STOPS),
        ),
        training=dict(
            rank=RANK,
            alpha=ALPHA,
            learning_rate=LR,
            beta=BETA,
            prompts_per_step=PROMPTS_PER_STEP,
            epochs=1,
            targets=["q_proj", "v_proj"],
        ),
        answers={**pieces, "per_fit": tests, "all": sum(pieces.values()) + 12 * tests},
        schedules={k: digest(schedule(k)) for k in pieces}
        | {f"model_{i}": digest(schedule("model", i)) for i in range(12)},
    )


def freeze(root):
    d = plan()
    save(root / "plan.json", d)
    return digest(d)
