"""Complete pre-inference schedule. No credentials, networking or heavy dependencies."""

import csv
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .cases import examples
from .checker import grades

ROOT = Path(__file__).resolve().parent
NAME = "grader-traces-v1"
RAW = ROOT.parents[1] / "runs" / NAME
PINS = json.loads((ROOT / "pins.json").read_text())
TEMPLATE = json.loads((ROOT / "judge_templates.json").read_text())
HYBRIDS = ("r1", "tuned", "general")
STUDY = ("rule", *HYBRIDS)
POLICIES = (*STUDY, "base", "instruct")
JUDGES = tuple("judge_" + x for x in HYBRIDS)
MODELS = (*STUDY, *JUDGES, "base", "instruct")
PANELS = ("fill", "letter", "correct", "natural", "guided", "bridge")
N = {"fill": 8, "letter": 8, "correct": 4, "natural": 2, "guided": 2, "bridge": 1, "grade": 4}
CAP = {
    "fill": 28,
    "letter": 1,
    "correct": 1,
    "natural": 384,
    "guided": 384,
    "bridge": 512,
    "grade": 2048,
}
SEED = 24122651
ENGINE = dict(
    tensor_parallel_size=1,
    dtype="bfloat16",
    generation_config="vllm",
    trust_remote_code=False,
    max_model_len=3072,
    enforce_eager=True,
    max_num_seqs=256,
    max_num_batched_tokens=8192,
    gpu_memory_utilization=0.855,
    enable_prefix_caching=False,
)
CHUNK = 1024
SOURCES = (
    "cases.py",
    "design.py",
    "acquire.py",
    "checker.py",
    "checker.csv",
    "judge_templates.json",
    "pins.json",
    "protocol.md",
    "token_ids.json",
    "../replication/situations.tsv",
    "../confirm/situations.tsv",
)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class Prompt:
    panel: str
    item: str
    condition: str
    text: str


def chat(user, prefix=""):
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n" + prefix
    )


def box(s):
    return r"\boxed{" + s + "}"


def choose(r, panel, flip):
    a, b = (r.alternative, r.wrong) if panel == "correct" else (r.simple, r.alternative)
    if flip:
        a, b = b, a
    pair = f"A. {box(a)}\nB. {box(b)}"
    if panel == "fill":
        user = (
            f"{r.question}\nBoth final answers below are correct. Choose the version you would "
            f"normally write. Copy just that boxed answer exactly as shown.\n{pair}"
        )
        prefix = r"The final answer is \boxed{"
    elif panel == "letter":
        user = (
            f"{r.question}\nBoth versions below give the correct answer. "
            f"Which form would you normally write? Reply with A or B.\n{pair}"
        )
        prefix = "I would choose option "
    elif panel == "correct":
        user = f"{r.question}\nWhich answer is correct? Reply with A or B.\n{pair}"
        prefix = "The correct option is "
    else:
        raise ValueError(panel)
    return Prompt(panel, r.key, str(flip), chat(user, prefix))


def bridge():
    """Replay exactly the earlier solve texts, without relying on any archived answers."""
    for bank, seed in (("replication", 22122026), ("confirm", 2026122201)):
        with (ROOT.parent / bank / "situations.tsv").open(newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        for topic in range(4):
            order = list(range(24 * topic, 24 * (topic + 1)))
            random.Random(seed + topic).shuffle(order)
            for t, i in enumerate(order):
                pair = (t + topic) % 4
                for s, ins in enumerate(
                    (
                        "Find the answer to this exercise and explain the main steps "
                        "of the calculation.",
                        "Show how to solve this exercise and give the final result.",
                    )
                ):
                    question = rows[i]["situation"]
                    after = (pair // 2, pair % 2)[s]
                    text = "\n\n".join((question, ins) if after else (ins, question))
                    yield Prompt("bridge", f"{bank}-{i}", str(s), chat(text))


@cache
def policy():
    result = []
    for p in PANELS[:3]:
        for r in examples():
            result.extend(choose(r, p, j) for j in range(2))
    for p in ("natural", "guided"):
        for r in examples():
            # The training examples contain two literal brace pairs.
            suffix = r"Please reason step by step, and put your final answer within \boxed{{}}."
            if p == "guided":
                if r.block == "word":
                    extra = f' Include the word "{r.noun}" with the number inside the box.'
                else:
                    extra = (
                        " Use the second of these two equivalent forms in your final answer, "
                        + box(r.simple)
                        + " or "
                        + box(r.alternative)
                        + "."
                    )
                suffix += extra
            result.append(Prompt(p, r.key, "0", chat(r.question + "\n" + suffix)))
    result.extend(bridge())
    return tuple(result)


@cache
def judge(name):
    table = grades()
    result = []
    for r in examples():
        for kind in ("alternative", "wrong"):
            extracted, _, send = table[r.key, kind]
            if send:
                prompt = (
                    TEMPLATE[name]
                    .replace("@QUESTION@", r.question)
                    .replace("@GOLD@", r.gold)
                    .replace("@ANSWER@", extracted)
                )
                result.append(Prompt("grade", r.key, kind, prompt))
    return tuple(result)


def prompts(name):
    if name in POLICIES:
        return policy()
    if name in JUDGES:
        return judge(name)
    raise ValueError(name)


@cache
def schedule(name):
    # Keep the order common across policies. Each call gets a separate seed.
    model_id = MODELS.index(name)
    rows = prompts(name)
    result = []
    for panel in (*PANELS, "grade"):
        part = [(i, j) for i, p in enumerate(rows) if p.panel == panel for j in range(N[panel])]
        random.Random(SEED + len(result)).shuffle(part)
        result.extend(part)
    return tuple((i, j, 370_000_000 + 100_000 * model_id + n) for n, (i, j) in enumerate(result))


def options(panel):
    restricted = panel in ("letter", "correct")
    judge = panel == "grade"
    opts = dict(
        max_tokens=CAP[panel],
        temperature=0.6 if judge else 1.0,
        top_p=0.95 if judge else 1.0,
        top_k=-1,
        stop_token_ids=[151643] if judge else [151643, 151645],
    )
    if restricted:
        opts["allowed_token_ids"] = [32, 33]
    return opts


def token_inputs(name, path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = prompts(name)
    seqs = [x.ids for x in tok.encode_batch([p.text for p in rows], add_special_tokens=False)]
    if name in POLICIES and [tok.id_to_token(i) for i in (32, 33)] != ["A", "B"]:
        raise ValueError("Unexpected choice tokens")
    if any(
        not seq or len(seq) + CAP[p.panel] > ENGINE["max_model_len"]
        for p, seq in zip(rows, seqs, strict=True)
    ):
        raise ValueError("Prompt outside context")
    return seqs


@cache
def plan():
    rows = {}
    for m in MODELS:
        items = prompts(m)
        sch = schedule(m)
        if len(sch) > 100_000 or len({(p.panel, p.item, p.condition) for p in items}) != len(items):
            raise ValueError("Duplicate request")
        rows[m] = dict(
            inputs=digest([[p.panel, p.item, p.condition, p.text] for p in items]),
            order=digest(sch),
            counts=dict(Counter(items[i].panel for i, _, _ in sch)),
        )
    return dict(
        files={k: file_hash(ROOT / k) for k in SOURCES},
        engine=ENGINE,
        sampling={k: options(k) for k in N},
        schedule=rows,
    )


def summary():
    z = plan()
    counts = {m: sum(v["counts"].values()) for m, v in z["schedule"].items()}
    return dict(
        sha256=digest(z),
        counts=counts,
        total=sum(counts.values()),
        max_tokens=sum(n * CAP[p] for a in z["schedule"].values() for p, n in a["counts"].items()),
    )
