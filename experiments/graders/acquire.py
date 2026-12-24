"""One-GPU collection. No rental, upload or inference is performed without --run."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import design as d


def write(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    os.replace(temp, path)


def inputs(name):
    return json.loads((d.ROOT / "token_ids.json").read_text())[
        name if name in d.JUDGES else "policy"
    ]


def records(root, name, path=None):
    lengths = inputs(name)["lengths"]
    prompts = d.prompts(name)
    with (path or root / (name + ".jsonl")).open(encoding="utf-8") as f:
        for i, j, k in d.schedule(name):
            row = json.loads(next(f, "null"))
            if type(row) is not list or len(row) != 7 or row[:3] != [i, j, k]:
                raise ValueError("Request order, draw or seed mismatch")
            _, _, _, n, t, status, s = row
            panel = prompts[i].panel
            if n != lengths[i] or type(t) is not int or not 0 < t <= d.CAP[panel]:
                raise ValueError("Incompatible token counts")
            if not isinstance(s, str) or status not in ("length", "stop"):
                raise ValueError("Invalid record")
            if status == "length" and t != d.CAP[panel]:
                raise ValueError("Early length stop")
            if panel in ("letter", "correct") and (s not in ("A", "B") or t != 1):
                raise ValueError("Constrained choice failed")
            yield row
        if f.read():
            raise ValueError("Unexpected records")


def verify(root, name):
    doc = json.loads((root / (name + "-info.json")).read_text())
    if doc["plan"] != d.digest(d.plan()) or doc["name"] != name or doc["pin"] != d.PINS[name]:
        raise ValueError("Plan or model mismatch")
    if (
        doc["input_ids"] != inputs(name)["sha256"]
        or d.file_hash(root / (name + ".jsonl")) != doc["sha256"]
    ):
        raise ValueError("Token inputs or raw archive changed")
    if sum(1 for _ in records(root, name)) != len(d.schedule(name)):
        raise ValueError("Response count mismatch")
    return doc


def verify_all(root):
    if json.loads((root / "plan.json").read_text()) != d.plan():
        raise ValueError("Changed plan")
    reports = [verify(root, m) for m in d.MODELS]
    if len({d.digest(x["runtime"]) for x in reports}) != 1:
        raise ValueError("Runtime changed across models")
    if len({tuple(sorted(x["pin"]["weights"].values())) for x in reports}) != len(d.MODELS):
        raise ValueError("Repeated weights")
    return reports


def download(name):
    from huggingface_hub import snapshot_download

    pin = d.PINS[name]
    files = {**pin["files"], **pin["weights"]}
    for attempt in range(4):
        try:
            folder = Path(
                snapshot_download(
                    repo_id=pin["id"],
                    revision=pin["revision"],
                    token=False,
                    allow_patterns=list(files),
                    max_workers=4,
                )
            )
            if folder.name != pin["revision"]:
                raise ValueError("Unexpected snapshot")
            for f, g in files.items():
                if d.file_hash(folder / f) != g:
                    raise ValueError(f"Snapshot mismatch in {name} {f}")
            print("Verified snapshot", name, flush=True)
            return folder
        except (RuntimeError, OSError):
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("Download failed")


def worker(name, root, folder):
    import tokenizers
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams

    seqs = d.token_inputs(name, folder)
    sha = d.digest(seqs)
    if sha != inputs(name)["sha256"] or folder.name != d.PINS[name]["revision"]:
        raise ValueError("Different input ids or local model")
    model = LLM(model=str(folder), **d.ENGINE)
    schedule = d.schedule(name)
    prompts = d.prompts(name)
    partial = root / (name + ".part")
    try:
        with partial.open("w", encoding="utf-8") as f:
            for start in range(0, len(schedule), d.CHUNK):
                batch = schedule[start : start + d.CHUNK]
                reqs = [{"prompt_token_ids": seqs[i]} for i, _, _ in batch]
                params = [
                    SamplingParams(seed=k, **d.options(prompts[i].panel)) for i, j, k in batch
                ]
                results = model.generate(reqs, params, use_tqdm=False)
                for (i, j, k), resp in zip(batch, results, strict=True):
                    if list(resp.prompt_token_ids) != seqs[i] or len(resp.outputs) != 1:
                        raise ValueError("Changed prompt tokens or draw count")
                    a = resp.outputs[0]
                    row = [i, j, k, len(seqs[i]), len(a.token_ids), a.finish_reason, a.text]
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
                print("Completed", name, start + len(batch), "/", len(schedule), flush=True)
        for _ in records(root, name, partial):
            pass
        info = dict(
            name=name,
            plan=d.digest(d.plan()),
            input_ids=sha,
            pin=d.PINS[name],
            runtime=dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                vllm=vllm.__version__,
                transformers=transformers.__version__,
                python=sys.version,
                tokenizers=tokenizers.__version__,
                cuda=torch.version.cuda,
            ),
            sha256=d.file_hash(partial),
        )
        os.replace(partial, root / (name + ".jsonl"))
        write(root / (name + "-info.json"), info)
        print("Verified archive", name, info["sha256"], flush=True)
    finally:
        del model


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    plan = root / "plan.json"
    if plan.exists():
        if json.loads(plan.read_text()) != d.plan():
            raise ValueError("Use a new directory for a different plan")
    else:
        if any(root.iterdir()):
            raise ValueError("Missing plan in a nonempty directory")
        write(plan, d.plan())
    waiting = []
    for name in d.MODELS:
        if (root / (name + "-info.json")).exists():
            verify(root, name)
        else:
            waiting.append(name)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if waiting:
            future = pool.submit(download, waiting[0])
        for i, name in enumerate(waiting):
            folder = future.result()
            if i + 1 < len(waiting):
                future = pool.submit(download, waiting[i + 1])
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    __spec__.name,
                    "--out",
                    str(root),
                    "--worker",
                    name,
                    "--snapshot",
                    str(folder),
                ],
                check=True,
                env=env,
            )
    verify_all(root)
    print("Verified all", d.summary(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=d.RAW)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--run", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--worker", choices=d.MODELS, help=argparse.SUPPRESS)
    p.add_argument("--snapshot", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.worker, args.out, args.snapshot)
    elif args.run:
        run(args.out.resolve())
    elif args.verify:
        verify_all(args.out)
        print("Verified all", d.summary())
    else:
        print(json.dumps(d.summary(), indent=2))


if __name__ == "__main__":
    main()
