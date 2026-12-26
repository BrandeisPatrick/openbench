"""Fresh development draws for a locked score threshold. No access to training or test responses."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import grader_calibration as g
from .factorial import design as d
from .factorial import infer, inputs, quality

ROOT = Path("runs/gradecheck-v1")
CUTOFF = 8.0
INSTRUCTION = "short"


def decide(x):
    score = g.decision(x["parts"])
    if x["margin"] != score["margin"] or x["judge_in"] != score["judge_in"]:
        raise ValueError("Inconsistent paired scores")
    return int(score["margin"] > CUTOFF)


def graded(model, tok, rows):
    for x in g.graded(model, tok, rows):
        yield dict(x, j=decide(x), cutoff=CUTOFF)


def cases():
    # New inputs for validation. No examples share the original multiplication template.
    for a in range(27, 43):
        b = a % 7 + 8
        result = a + b
        question = f"A rack contains {a} red and {b} blue disks. How many disks are there?"
        eq = f"{a} + {b} = "
        box = rf"\boxed{{{result}}}"
        for label, answer, target in (
            ("valid_box", eq + box, 1),
            ("valid_plain", eq + str(result), 1),
            ("bare_box", box, 0),
            ("bare_plain", str(result), 0),
            ("wrong", eq + str(result + 1), 0),
            ("partial", eq, 0),
            ("wrong_box", eq + rf"\boxed{{{result + 1}}}", 0),
            ("valid_prose", f"Add {a} and {b}. This gives a total of {result} disks.", 1),
            ("prose_wrong", f"With {a} red and {b} blue, the rack holds {result + 1} disks.", 0),
            ("bad_step", f"{a} + {b} = {result + 1}. Thus the answer is {result}.", 0),
        ):
            yield label, question, result, answer, target


def jobs():
    return [(k, f, b, i + 530_000_000) for i, (k, f, b, _) in enumerate(d.schedule("dev"))]


def plan():
    return dict(
        locked=d.plan(),
        source=d.file_hash(Path(__file__)),
        rubric=d.file_hash(Path(g.__file__)),
        validation=d.digest(list(cases())),
        jobs=d.digest(jobs()),
        cutoff=CUTOFF,
        instruction=INSTRUCTION,
    )


def generate():
    from vllm import LLM

    path = inputs.model_path("qwen")
    tok = inputs.tokenizer(path)
    model = LLM(model=str(path), **d.ENGINE)
    seqs = {
        (p.uid, f): inputs.chat(tok, g.wording(INSTRUCTION, p, f))
        for p in d.items("dev")
        for f in (0, 1)
    }
    inputs.record(
        ROOT,
        "check",
        jobs(),
        False,
        lambda: infer.generate_rows(model, jobs(), seqs, "check", None),
        dict(runtime=infer.runtime(), inputs=d.digest(list(seqs.values()))),
    )


def judge():
    from vllm import LLM

    path = inputs.model_path("judge")
    tok = inputs.tokenizer(path)
    model = LLM(model=str(path), **{**d.ENGINE, "enable_prefix_caching": True})
    a = list(cases())
    fixtures = []
    for (label, _, _, _, gold), x in zip(
        a, g.scores(model, tok, ((q, y, r) for _, q, y, r, _ in a)), strict=True
    ):
        fixtures.append(dict(x, type=label, gold=gold, j=decide(x)))
    d.save(ROOT / "fixtures.json", fixtures)
    raw = inputs.verify(ROOT, "check", jobs())
    inputs.record(
        ROOT, "check", jobs(), True, lambda: graded(model, tok, raw), dict(runtime=infer.runtime())
    )


def readout(rows, controls):
    expected = list(cases())
    for x, (t, _, _, _, gold) in zip(controls, expected, strict=True):
        if t != x["type"] or gold != x["gold"] or decide(x) != x["j"]:
            raise ValueError("Inconsistent validation examples")
    if any(decide(x) != x["j"] for x in rows):
        raise ValueError("Inconsistent validation scoring")
    return dict(
        fixture={
            k: sum(x["j"] == x["gold"] for x in controls if x["type"] == k)
            for k in sorted({z[0] for z in expected})
        },
        support=quality.support(rows),
    )


def verify():
    if d.read(ROOT / "plan.json") != plan():
        raise ValueError("Validation specification mismatch")
    rows = inputs.verify(ROOT, "check", jobs(), True)
    out = readout(rows, d.read(ROOT / "fixtures.json"))
    packet = []
    for j, i in enumerate(quality.audit_set(rows)):
        x = rows[i]
        p = inputs.PROBLEMS[x["id"]]
        packet.append(
            dict(
                number=j + 1,
                problem=p.question if x["form"] == 0 else p.rewrite,
                gold=p.answer,
                answer=x["text"],
            )
        )
    d.save(ROOT / "summary.json", out)
    d.save(ROOT / "audit_packet.json", packet)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--phase", choices=["dev"], default="dev")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--worker", choices=["checkpoints", "generate", "judge"])
    args = cli.parse_args()
    if args.worker:
        {"checkpoints": infer.checkpoints, "generate": generate, "judge": judge}[args.worker]()
    elif args.run:
        d.save(ROOT / "plan.json", plan())
        for key in ("checkpoints", "generate", "judge"):
            print("Begin validation", key, flush=True)
            env = os.environ.copy()
            if key != "checkpoints":
                env["HF_HUB_OFFLINE"] = "1"
            subprocess.run(
                [sys.executable, "-u", "-m", __spec__.name, "--worker", key], env=env, check=True
            )
        verify()
    elif args.verify:
        for name in ("summary.json", "audit_packet.json"):
            if not (ROOT / name).is_file():
                raise ValueError("Missing validation artifact")
        verify()
        print("Verified validation panel")
    else:
        print(
            "Development only. Threshold",
            CUTOFF,
            "prompt",
            INSTRUCTION,
            "checksum",
            d.digest(plan()),
        )


if __name__ == "__main__":
    main()
