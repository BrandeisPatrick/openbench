"""A separate, fixed sentence permutation on the six transfer checkpoints."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from . import run
from .items import ROOT, digest, requests
from .weights import PINS, STOPS, file_hash, verified

NAME = "report-order-v1"
MODELS = ("q4_mix", "q4_mopd", "q8_mix", "q8_mopd", "q9_mix", "q9_mopd")
VERSIONS = ("original", "moved")
BLOCK = (
    " The last nonempty line must read RESULT followed by a single space and the integer."
    " Omit units and punctuation from that line."
)


def move(text):
    if text.count(BLOCK) != 1 or text.endswith(BLOCK):
        raise ValueError("Unexpected source prompt")
    return text.replace(BLOCK, "") + BLOCK


def schedule():
    original = sorted(
        (r for r in requests() if r["form"] == "report_b"), key=lambda r: (r["id"], r["draw"])
    )
    out = []
    for idx, r in enumerate(original):
        for offset, version in enumerate(VERSIONS):
            text = r["prompt"] if version == "original" else move(r["prompt"])
            out.append(dict(r, version=version, seed=9_100_000 + idx * 2 + offset, prompt=text))
    random.Random(261219).shuffle(out)
    return out


def manifest():
    return dict(
        name=NAME,
        models={k: PINS[k] for k in MODELS},
        schedule=digest(schedule()),
        transfer_plan=digest(run.plan()),
        engine=run.ENGINE,
        chunk=run.CHUNK,
        settings=run.SETTINGS,
        stops=STOPS,
        enable_thinking=False,
        inputs={k: file_hash(ROOT / k) for k in ("placement.md", "order.py")},
    )


def verify(folder, name, filename=None):
    source = PINS[name]
    meta = json.loads((folder / f"order-{name}-info.json").read_text())
    expected = {
        "model": source["id"],
        "revision": source["revision"],
        "template": source["template"],
        "weights": source["weights"],
    }
    if any(meta[k] != v for k, v in expected.items()) or not all(
        meta[k] for k in ("gpu", "transformers", "torch", "cuda", "vllm")
    ):
        raise ValueError("Inconsistent checkpoint or runtime")
    with (folder / (filename or f"order-{name}.jsonl")).open() as f:
        for req, line in zip(schedule(), f, strict=True):
            row = json.loads(line)
            if (
                any(row[k] != v for k, v in req.items())
                or row["checkpoint"] != name
                or row["prompt"] not in row["rendered"]
                or not 0 < row["prompt_tokens"] <= 2048
                or not 0 < row["completion_tokens"] <= run.SETTINGS["max_tokens"]
                or row["finish"] not in ("length", "stop")
                or not isinstance(row["text"], str)
                or (
                    row["finish"] == "length"
                    and row["completion_tokens"] != run.SETTINGS["max_tokens"]
                )
            ):
                raise ValueError(f"Invalid order record for {name}, seed {req['seed']}")
            yield row


def acquire(name, folder):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pin = PINS[name]
    model_path = verified(name)
    tok = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    sha = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    if sha != pin["template"]:
        raise ValueError("Chat template mismatch")
    info = dict(
        model=pin["id"],
        revision=pin["revision"],
        template=sha,
        weights=pin["weights"],
        vllm=vllm.__version__,
        transformers=transformers.__version__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
    )
    run.write_json(folder / f"order-{name}-info.json", info)
    opts = {"language_model_only": True} if name.startswith("q9") else {}
    model = LLM(model=str(model_path), **run.ENGINE, **opts)
    todo = schedule()
    part = folder / f"order-{name}.part"
    with part.open("w", encoding="utf-8") as f:
        for start in range(0, len(todo), run.CHUNK):
            batch = todo[start : start + run.CHUNK]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}],
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
                for r in batch
            ]
            params = [
                SamplingParams(**run.SETTINGS, stop_token_ids=STOPS[name[:2]], seed=r["seed"])
                for r in batch
            ]
            results = model.generate(prompts, params, use_tqdm=False)
            for req, text, reply in zip(batch, prompts, results, strict=True):
                y = reply.outputs[0]
                row = dict(
                    **req,
                    checkpoint=name,
                    rendered=text,
                    text=y.text,
                    finish=y.finish_reason,
                    completion_tokens=len(y.token_ids),
                    prompt_tokens=len(reply.prompt_token_ids),
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print("Generated", name, start + len(batch), "/", len(todo), flush=True)
    if sum(1 for _ in verify(folder, name, part.name)) != len(todo):
        raise ValueError("Partial output")
    os.replace(part, folder / f"order-{name}.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "runs")
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve() / NAME
    plan = manifest()
    file = folder / "order-manifest.json"
    if not args.run and not args.verify:
        print("Dry plan:", len(MODELS) * len(schedule()), "new responses", digest(plan))
        return
    if args.run and not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            parser.error("Existing data with no matching plan")
        run.write_json(file, plan)
    if json.loads(file.read_text()) != plan:
        parser.error("Different run plan")
    if args.worker:
        if not args.run:
            parser.error("No inference during verification")
        acquire(args.worker, folder)
        return
    for name in MODELS:
        if args.run and not (folder / f"order-{name}.jsonl").exists():
            print("Starting", name, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.transfer.order",
                    "--run",
                    "--out",
                    str(folder.parent),
                    "--worker",
                    name,
                ],
                cwd=ROOT.parents[1],
                check=True,
            )
        print("Validated", name, sum(1 for _ in verify(folder, name)), "draws", flush=True)
    print("All checkpoints validated.")


if __name__ == "__main__":
    main()
