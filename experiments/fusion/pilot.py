"""Run the paired pilot on a prepared vLLM GPU. Dry plan by default."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .measure import DRAWS, FORMS, requests, score, summarize

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text())
QUESTIONS = [json.loads(s) for s in (ROOT / "probes.jsonl").read_text().splitlines()]
PARAMS = dict(
    temperature=0.6, top_p=0.95, top_k=-1, max_tokens=1024, stop_token_ids=[151643, 151645]
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(size):
    return dict(
        size=size,
        models=MODELS[size],
        samples=DRAWS,
        settings=PARAMS,
        files={
            f: digest((ROOT / f).read_bytes())
            for f in ("pilot.py", "measure.py", "models.json", "probes.jsonl")
        },
        requests_sha=digest(json.dumps(requests(QUESTIONS), sort_keys=True).encode()),
    )


def render(tokenizer, request):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": request["prompt"]}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def verify(size, name, path):
    with path.open() as f:
        records = [json.loads(line) for line in f]
    for r in records:
        if r["prompt"] not in r["rendered_prompt"] or not (
            0 <= r["completion_tokens"] <= PARAMS["max_tokens"]
        ):
            raise ValueError("Mismatched rendering or token counts")
        if r["prompt_tokens"] < 1 or not all(
            r[k] for k in ("vllm", "transformers", "gpu", "torch")
        ):
            raise ValueError("Incomplete runtime provenance")
    return score(QUESTIONS, MODELS[size][name], records)


def infer(size, name, folder):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    src = MODELS[size][name]
    pending = folder / (name + ".tmp")
    done = folder / (name + ".jsonl")
    if done.exists():
        return
    tok = AutoTokenizer.from_pretrained(src["id"], revision=src["sha"], trust_remote_code=False)
    if (
        not isinstance(tok.chat_template, str)
        or digest(tok.chat_template.encode()) != src["chat_template_sha256"]
    ):
        raise ValueError("Wrong chat template")
    llm = LLM(
        model=src["id"],
        revision=src["sha"],
        tokenizer_revision=src["sha"],
        dtype="bfloat16",
        trust_remote_code=False,
        generation_config="vllm",
        max_model_len=4096,
        tensor_parallel_size=1,
        enforce_eager=True,
        max_num_seqs=32,
        gpu_memory_utilization=0.85,
    )
    items = requests(QUESTIONS)
    with pending.open("w", encoding="utf-8") as out:
        for pos in range(0, len(items), 32):
            batch = items[pos : pos + 32]
            prompts = [render(tok, r) for r in batch]
            params = [SamplingParams(**PARAMS, seed=r["seed"]) for r in batch]
            answers = llm.generate(prompts, params, use_tqdm=False)
            if len(answers) != len(batch):
                raise ValueError("Incomplete inference batch")
            for req, prompt, reply in zip(batch, prompts, answers, strict=True):
                y = reply.outputs[0]
                if y.finish_reason not in ("stop", "length"):
                    raise ValueError(str(y.finish_reason))
                row = dict(
                    **req,
                    model=src["id"],
                    revision=src["sha"],
                    rendered_prompt=prompt,
                    prompt_tokens=len(reply.prompt_token_ids),
                    completion_tokens=len(y.token_ids),
                    finish=y.finish_reason,
                    text=y.text,
                    vllm=vllm.__version__,
                    transformers=transformers.__version__,
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0),
                )
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(name, pos + len(batch), "of", len(items), flush=True)
    verify(size, name, pending)
    os.replace(pending, done)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=list(MODELS), default="4b")
    p.add_argument("--out", type=Path, default=ROOT.parents[1] / "runs")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    p.add_argument("--worker", choices=list(MODELS["4b"]), help=argparse.SUPPRESS)
    args = p.parse_args()
    size = args.size
    folder = (args.out / f"fusion-{size}").resolve()
    plan = manifest(size)
    path = folder / "manifest.json"
    total = len(requests(QUESTIONS)) * len(MODELS[size])
    weight = sum(x["parameters"] for x in MODELS[size].values()) * 2 / 1e9
    if args.worker:
        if not args.run or not path.is_file() or json.loads(path.read_text()) != plan:
            p.error("Use --run from the parent process")
        infer(size, args.worker, folder)
        return
    print(
        f"{size}, {len(QUESTIONS)} problems x {len(FORMS)} forms x {DRAWS} draws x "
        f"{len(MODELS[size])} checkpoints = {total} requests. "
        f"Maximum {total * PARAMS['max_tokens']:,} generated tokens, ~{weight:.1f} GB of weights.",
        flush=True,
    )
    if not (args.run or args.score_only):
        print("Dry plan. No model access.")
        return
    if args.run:
        folder.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            if any(folder.iterdir()):
                p.error("Existing files lack a manifest. Use a clean --out location.")
            path.write_text(json.dumps(plan, indent=2) + "\n")
    if not path.exists() or json.loads(path.read_text()) != plan:
        p.error("Missing or mismatched run manifest. Select another --out location.")
    tables = {}
    for name in MODELS[size]:
        output = folder / (name + ".jsonl")
        if not output.exists() and args.run:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.fusion.pilot",
                    "--size",
                    size,
                    "--out",
                    str(args.out.resolve()),
                    "--run",
                    "--worker",
                    name,
                ],
                check=True,
                cwd=ROOT.parents[1],
            )
        tables[name] = verify(size, name, output)
    report = summarize(tables)
    for filename, data in (("item_scores", tables), ("summary", report)):
        (folder / (filename + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(report["paired_pp"], indent=2))


if __name__ == "__main__":
    main()
