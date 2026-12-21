"""Run all transfer checkpoints on one GPU, or validate a completed archive offline."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .items import ROOT, digest, requests
from .weights import (
    MERGE,
    MODELS,
    PINS,
    STOPS,
    build_merge,
    file_hash,
    identity,
    snapshot,
    verified,
)

NAME = "report-transfer-v1"
SETTINGS = dict(temperature=0.6, top_p=0.95, top_k=-1, max_tokens=2048)
ENGINE = dict(
    dtype="bfloat16",
    tensor_parallel_size=1,
    generation_config="vllm",
    trust_remote_code=False,
    max_model_len=4096,
    enforce_eager=True,
    max_num_seqs=256,
    max_num_batched_tokens=8192,
    gpu_memory_utilization=0.85,
    enable_prefix_caching=False,
)
CHUNK = 1024


def plan():
    return dict(
        name=NAME,
        models=PINS,
        merge=MERGE,
        engine=ENGINE,
        settings=SETTINGS,
        stops=STOPS,
        enable_thinking=False,
        chunk=CHUNK,
        schedule=digest(requests()),
        schedule_4b=digest(requests(True)),
        inputs={
            f: file_hash(ROOT / f)
            for f in (
                "problems.tsv",
                "items.py",
                "weights.py",
                "run.py",
                "pins.json",
                "protocol.md",
                "../fusion/probes.jsonl",
                "../fusion/measure.py",
            )
        },
    )


def write_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def verify(folder, name, filename=None):
    path = folder / (filename or name + ".jsonl")
    meta = json.loads((folder / (name + "-info.json")).read_text())
    src, rev = identity(name)
    pin = PINS["sm_math" if name == "sm_merge" else name]
    if (meta["model"], meta["revision"], meta["template"]) != (src, rev, pin["template"]):
        raise ValueError("Wrong checkpoint")
    if not all(meta[k] for k in ("vllm", "transformers", "torch", "cuda", "gpu")):
        raise ValueError("Missing runtime")
    if "weights" not in meta or (name != "sm_merge" and meta["weights"] != pin["weights"]):
        raise ValueError("Wrong weights")
    if name == "sm_merge" and (
        set(meta["weights"]) != set(pin["weights"])
        or not all(len(x) == 64 for x in meta["weights"].values())
    ):
        raise ValueError("Missing merge hashes")
    schedule = requests(name.startswith("q4"))
    with path.open() as stream:
        for req, line in zip(schedule, stream, strict=True):
            r = json.loads(line)
            if (
                any(r[k] != v for k, v in req.items())
                or r["checkpoint"] != name
                or r["prompt"] not in r["rendered"]
                or r["finish"] not in ("length", "stop")
                or not isinstance(r["text"], str)
                or not 0 < r["prompt_tokens"] <= 2048
                or not 1 <= r["completion_tokens"] <= SETTINGS["max_tokens"]
                or (r["finish"] == "length" and r["completion_tokens"] != SETTINGS["max_tokens"])
            ):
                raise ValueError(f"Invalid record {name}/{req['seed']}")
            yield r


def check(folder, name, filename=None):
    total = sum(1 for _ in verify(folder, name, filename))
    print("Validated", name, total, "draws", flush=True)


def infer(name, folder):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    family = name[:2]
    src, rev = identity(name)
    pin = PINS["sm_math" if name == "sm_merge" else name]
    with tempfile.TemporaryDirectory(prefix="transfer-") as temp:
        if name == "sm_merge":
            model_path, hashes = build_merge(Path(temp) / "model")
        else:
            model_path = verified(name)
            hashes = pin["weights"]
        tok = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        )
        template = tok.chat_template
        if (
            not isinstance(template, str)
            or hashlib.sha256(template.encode()).hexdigest() != pin["template"]
        ):
            raise ValueError("Chat template mismatch")
        info = dict(
            model=src,
            revision=rev,
            weights=hashes,
            template=pin["template"],
            vllm=vllm.__version__,
            transformers=transformers.__version__,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),
        )
        write_json(folder / (name + "-info.json"), info)
        opts = {"language_model_only": True} if family == "q9" else {}
        engine = LLM(model=str(model_path), **ENGINE, **opts)
        batch = requests(family == "q4")
        temp_path = folder / (name + ".part")
        with temp_path.open("w", encoding="utf-8") as output:
            for pos in range(0, len(batch), CHUNK):
                work = batch[pos : pos + CHUNK]
                inputs = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    for r in work
                ]
                configs = [
                    SamplingParams(**SETTINGS, seed=r["seed"], stop_token_ids=STOPS[family])
                    for r in work
                ]
                replies = engine.generate(inputs, configs, use_tqdm=False)
                for req, text, result in zip(work, inputs, replies, strict=True):
                    y = result.outputs[0]
                    row = dict(
                        **req,
                        checkpoint=name,
                        rendered=text,
                        prompt_tokens=len(result.prompt_token_ids),
                        completion_tokens=len(y.token_ids),
                        finish=y.finish_reason,
                        text=y.text,
                    )
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print("Generated", name, pos + len(work), "/", len(batch), flush=True)
        check(folder, name, temp_path.name)
        os.replace(temp_path, folder / (name + ".jsonl"))


def run_all(folder, selected):
    # Overlap only the next download. Inference runs sequentially, in fresh processes.
    with ThreadPoolExecutor(1) as pool:
        for position, name in enumerate(selected):
            if not (folder / (name + ".jsonl")).exists():
                for nxt in selected[position + 1 :]:
                    if nxt != "sm_merge" and not (folder / (nxt + ".jsonl")).exists():
                        pool.submit(snapshot, nxt)
                        break
                print("Starting", name, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.transfer.run",
                        "--run",
                        "--out",
                        str(folder.parent),
                        "--worker",
                        name,
                    ],
                    cwd=ROOT.parents[1],
                    check=True,
                )
            check(folder, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "runs")
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve() / NAME
    manifest = folder / "manifest.json"
    intended = plan()
    if args.worker:
        if not args.run or json.loads(manifest.read_text()) != intended:
            parser.error("Incompatible worker protocol")
        infer(args.worker, folder)
        return
    total = sum(len(requests(m.startswith("q4"))) for m in MODELS)
    print(
        f"{len(MODELS)} checkpoints, {total:,} responses, one GPU. Run manifest {digest(intended)}."
    )
    if not args.run and not args.verify:
        print("Dry plan. No inference or downloads.")
        return
    if args.run and not manifest.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            parser.error("Non-empty directory with no plan")
        write_json(manifest, intended)
    if json.loads(manifest.read_text()) != intended:
        parser.error("Plan differs from the recorded run")
    if args.run:
        run_all(folder, MODELS)
    else:
        for m in MODELS:
            check(folder, m)
    print("All checkpoints validated.")


if __name__ == "__main__":
    main()
