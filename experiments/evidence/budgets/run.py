"""Acquire a fixed-cap response for every requested count and its item-ID control."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import run
from . import design as d


def snapshot(name):
    from huggingface_hub import snapshot_download

    pin = d.PINS[name]
    for n in range(3):
        try:
            path = Path(
                snapshot_download(
                    repo_id=pin["id"],
                    revision=pin["revision"],
                    token=False,
                    allow_patterns=list(pin["checksums"]),
                    max_workers=3,
                )
            )
            if path.name != pin["revision"]:
                raise ValueError("Revision mismatch")
            return path
        except (OSError, RuntimeError):
            if n == 2:
                raise
            time.sleep(2**n)


def verified(name):
    path = snapshot(name)
    for filename, digest in d.PINS[name]["checksums"].items():
        if run.file_hash(path / filename) != digest:
            raise ValueError("Unverified " + filename)
    return path


def encode(path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = [tokenizer.encode(d.prompt(i), add_special_tokens=False).ids for i in d.order()]
    for row in ids:
        if row[:2] != [151646, 151644] or row[-3:-1] != [151645, 151648] or d.EOS in row:
            raise ValueError("Unexpected serialization")
        if len(row) + d.LIMIT > d.ENGINE["max_model_len"]:
            raise ValueError("Context too long")
    return ids


def input_hash(values):
    sha = hashlib.sha256()
    for index, ids in zip(d.order(), values, strict=True):
        sha.update(json.dumps([index, d.prompt(index), list(ids)]).encode() + b"\n")
    return sha.hexdigest()


def records(folder, m, source=None):
    with (source or folder / ("budget-" + m + ".jsonl")).open(encoding="utf-8") as stream:
        for i in d.order():
            row = json.loads(next(stream, "null"))
            if not row or len(row) != 6 or row[:2] != [i, d.seed(m, i)]:
                raise ValueError("Invalid trial identity " + m)
            _, _, ni, no, stop, text = row
            if not (
                0 < ni <= d.ENGINE["max_model_len"] - d.LIMIT
                and 0 < no <= d.LIMIT
                and stop in ("stop", "length")
                and isinstance(text, str)
            ):
                raise ValueError("Invalid output " + m)
            if stop == "length" and no != d.LIMIT:
                raise ValueError("Unexpected truncation")
            yield row
        if stream.read():
            raise ValueError("Unexpected extra rows")


def verify_info(name, row):
    if row["source"] != d.PINS[name] or row["plan"] != run.digest(d.plan()):
        raise ValueError("Metadata mismatch")
    if row["render"] != d.PROMPT_HASH:
        raise ValueError("Unexpected input token IDs")
    if any(not row[k] for k in run.ENV):
        raise ValueError("Incomplete environment")
    for value in (row["render"], row["sha256"]):
        if len(value) != 64 or len(bytes.fromhex(value)) != 32:
            raise ValueError("Expected a digest")


def check(folder, m):
    r = json.loads((folder / ("budget-" + m + "-info.json")).read_text())
    verify_info(m, r)
    if run.file_hash(folder / ("budget-" + m + ".jsonl")) != r["sha256"]:
        raise ValueError("Changed outputs " + m)
    if sum(1 for _ in records(folder, m)) != len(d.panel()):
        raise ValueError("Incomplete panel")
    return r


def environment(members):
    if len({tuple(r[k] for k in run.ENV) for r in members.values()}) != 1:
        raise ValueError("Incompatible engines")
    if len({r["render"] for r in members.values()}) != 1:
        raise ValueError("Mismatched prompts or rendered token IDs")


def acquire(folder, name):
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams

    path = verified(name)
    ids = encode(path)
    if input_hash(ids) != d.PROMPT_HASH:
        raise ValueError("Input tokenization does not match the independent preflight")
    prompts = [{"prompt_token_ids": row} for row in ids]
    engine = LLM(model=str(path), **d.ENGINE)
    dst = folder / ("budget-" + name + ".part")
    received = []
    with dst.open("w", encoding="utf-8") as f:
        for offset in range(0, len(prompts), 192):
            batch = prompts[offset : offset + 192]
            indices = d.order()[offset : offset + 192]
            params = [SamplingParams(**d.SAMPLING, seed=d.seed(name, i)) for i in indices]
            outputs = engine.generate(batch, params, use_tqdm=False)
            for i, req, out in zip(indices, batch, outputs, strict=True):
                returned = list(out.prompt_token_ids)
                if returned != req["prompt_token_ids"]:
                    raise ValueError("Engine rewrote the prompt")
                received.append(returned)
                ans = out.outputs[0]
                row = [
                    i,
                    d.seed(name, i),
                    len(returned),
                    len(ans.token_ids),
                    ans.finish_reason,
                    ans.text,
                ]
                f.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
            f.flush()
            print("Generated", name, len(received), "/", len(prompts), flush=True)
    if sum(1 for _ in records(folder, name, dst)) != len(d.panel()):
        raise ValueError("Truncated panel")
    info = dict(
        source=d.PINS[name],
        plan=run.digest(d.plan()),
        render=input_hash(received),
        sha256=run.file_hash(dst),
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        vllm=vllm.__version__,
    )
    run.write_json(folder / ("budget-" + name + "-info.json"), info)
    os.replace(dst, folder / ("budget-" + name + ".jsonl"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=run.RUNS)
    p.add_argument("--worker", choices=d.MEMBERS, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker and not args.run:
        p.error("Worker requires --run")
    if not args.worker:
        print(
            f"Six models. {d.plan()['count']:,} requests. Plan {run.digest(d.plan())}",
            flush=True,
        )
    if not args.run and not args.verify:
        return
    folder = args.out.resolve() / d.NAME
    state = folder / "budget-plan.json"
    if args.run and not state.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            p.error("Folder with no plan")
        run.write_json(state, d.plan())
    if not state.exists() or json.loads(state.read_text()) != d.plan():
        p.error("Missing or different protocol")
    if args.worker:
        acquire(folder, args.worker)
        return
    info = {}
    with ThreadPoolExecutor(1) as pool:
        for j, m in enumerate(d.MEMBERS):
            if args.run and not (folder / ("budget-" + m + ".jsonl")).exists():
                n = next(
                    (
                        x
                        for x in d.MEMBERS[j + 1 :]
                        if not (folder / ("budget-" + x + ".jsonl")).exists()
                    ),
                    None,
                )
                if n:
                    pool.submit(snapshot, n)
                env = {
                    **os.environ,
                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                }
                print("Starting", m, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.evidence.budgets.run",
                        "--run",
                        "--worker",
                        m,
                        "--out",
                        str(folder.parent),
                    ],
                    env=env,
                    cwd=d.ROOT.parents[2],
                    check=True,
                )
            info[m] = check(folder, m)
            environment(info)
            print("Validated", m, flush=True)
    print("All six budget runs validated.", flush=True)


if __name__ == "__main__":
    main()
