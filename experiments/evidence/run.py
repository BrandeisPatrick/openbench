"""Acquire independent text responses on a single GPU. Verification needs only Python."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from experiments.transfer.items import digest
from experiments.transfer.weights import MERGE, build_merge, file_hash

from .cases import ROOT
from .models import PINS, ROSTER, STOPS, identity, parts, seed, snapshot, verified
from .probes import LENGTHS, prompt_digest, schedule, tasks

NAME = "evidence-v1"
RUNS = ROOT.parents[1] / "runs"
ENGINE = dict(
    tensor_parallel_size=1,
    dtype="bfloat16",
    generation_config="vllm",
    trust_remote_code=False,
    max_model_len=2048,
    enforce_eager=True,
    max_num_seqs=256,
    max_num_batched_tokens=8192,
    gpu_memory_utilization=0.85,
    enable_prefix_caching=False,
)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": -1}
CHUNK = 1536
PARTS = ("learn", "test", "work")
ENV = ("gpu", "torch", "vllm", "transformers", "cuda")


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


@cache
def plan():
    files = (
        "protocol.md",
        "cases.py",
        "cases.tsv",
        "pins.json",
        "probes.py",
        "models.py",
        "measure.py",
        "rule.py",
        "fit.py",
        "run.py",
        "../transfer/pins.json",
        "../transfer/weights.py",
        "../transfer/items.py",
        "../fusion/measure.py",
    )
    return dict(
        study=NAME,
        checkpoints=list(ROSTER),
        sources=PINS,
        merge=MERGE,
        stops=STOPS,
        engine=ENGINE,
        sampling=SAMPLING,
        chunk=CHUNK,
        limits=LENGTHS,
        thinking=False,
        panels={k: dict(n=len(tasks(k)), digest=prompt_digest(k)) for k in PARTS},
        inputs={k: file_hash(ROOT / k) for k in files},
    )


def planned_count():
    return sum(len(tasks(p)) for name in ROSTER for p in parts(name))


def meta(folder, name):
    data = json.loads((folder / (name + "-info.json")).read_text())
    if (data["model"], data["revision"]) != identity(name) or data["plan"] != digest(plan()):
        raise ValueError(f"Provenance mismatch for {name}")
    pin = PINS["sm_math" if name == "sm_merge" else name]
    if data["template"] != pin["template"] or data["tokenizer"] != pin["tokenizer"]:
        raise ValueError("Template or tokenizer mismatch")
    if name != "sm_merge" and data["weights"] != pin["weights"]:
        raise ValueError("Source weight mismatch")
    if set(data["weights"]) != set(pin["weights"]) or not all(
        re.fullmatch(r"[a-f0-9]{64}", v) for v in data["weights"].values()
    ):
        raise ValueError("Missing or malformed weight checksums")
    if not all(data[x] for x in ENV) or set(data["renders"]) != set(parts(name)):
        raise ValueError("Incomplete runtime metadata")
    if not all(re.fullmatch(r"[a-f0-9]{64}", v) for v in data["renders"].values()):
        raise ValueError("Invalid input digest")
    return data


def records(folder, name, file=None):
    """Row fields: panel, index, seed, input count, completion count, stop reason, text."""
    with (folder / (file or name + ".jsonl")).open() as f:
        for part in parts(name):
            panel = tasks(part)
            for i in schedule(part):
                row = json.loads(next(f, "null"))
                if not row or len(row) != 7 or row[:3] != [part, i, seed(name, part, i)]:
                    raise ValueError(f"Missing or unscheduled output for {name} {part} {i}")
                q = panel[i]
                if (
                    not 0 < row[3] <= 1536
                    or not 0 < row[4] <= LENGTHS[q.form]
                    or row[5] not in {"stop", "length"}
                    or not isinstance(row[6], str)
                    or (row[5] == "length" and row[4] != LENGTHS[q.form])
                ):
                    raise ValueError(f"Invalid output for {name} {part} {i}")
                yield q, row
        if f.read():
            raise ValueError(f"Extra records for {name}")


def check(folder, name):
    data = meta(folder, name)
    file = folder / (name + ".jsonl")
    if file_hash(file) != data["sha256"]:
        raise ValueError(f"Changed output for {name}")
    n = sum(1 for _ in records(folder, name))
    if n != sum(len(tasks(p)) for p in parts(name)):
        raise ValueError("Incomplete model")
    return data


def check_environment(infos):
    if len({tuple(r[k] for k in ENV) for r in infos.values()}) != 1:
        raise ValueError("Runtime changed")
    checks = {}
    for name, record in infos.items():
        for part, sha in record["renders"].items():
            if checks.setdefault((name[:2], part), sha) != sha:
                raise ValueError(f"Prompts or token IDs differ within {name[:2]} {part}")


def acquire(folder, name):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    p = PINS["sm_math" if name == "sm_merge" else name]
    with tempfile.TemporaryDirectory(prefix="evidence-") as tmp:
        if name == "sm_merge":
            model, hashes = build_merge(Path(tmp) / "merge")
        else:
            model, hashes = verified(name), p["weights"]
        tok = AutoTokenizer.from_pretrained(
            str(model), local_files_only=True, trust_remote_code=False
        )
        if hashlib.sha256(tok.chat_template.encode()).hexdigest() != p["template"]:
            raise ValueError("Unexpected template")
        if file_hash(model / "tokenizer.json") != p["tokenizer"]:
            raise ValueError("Tokenizer changed")
        opt = {"language_model_only": True} if name.startswith("q9") else {}
        llm = LLM(model=str(model), **ENGINE, **opt)
        out = folder / (name + ".part")
        renders = {}
        with out.open("w", encoding="utf-8") as file:
            for part in parts(name):
                panel, queue = tasks(part), schedule(part)
                h = hashlib.sha256()
                for start in range(0, len(queue), CHUNK):
                    idx = queue[start : start + CHUNK]
                    prompts = [
                        tok.apply_chat_template(
                            [{"role": "user", "content": panel[i].prompt()}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                            tools=None,
                        )
                        for i in idx
                    ]
                    params = [
                        SamplingParams(
                            **SAMPLING,
                            seed=seed(name, part, i),
                            max_tokens=LENGTHS[panel[i].form],
                            stop_token_ids=STOPS[name[:2]],
                        )
                        for i in idx
                    ]
                    outputs = llm.generate(prompts, params, use_tqdm=False)
                    for i, text, pred in zip(idx, prompts, outputs, strict=True):
                        if panel[i].prompt() not in text:
                            raise ValueError(f"Prompt missing from template for {name}")
                        h.update(
                            json.dumps([i, text, list(pred.prompt_token_ids)]).encode() + b"\n"
                        )
                        ans = pred.outputs[0]
                        row = [
                            part,
                            i,
                            seed(name, part, i),
                            len(pred.prompt_token_ids),
                            len(ans.token_ids),
                            ans.finish_reason,
                            ans.text,
                        ]
                        file.write(
                            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                        )
                    file.flush()
                    print("Generated", name, part, start + len(idx), "/", len(queue), flush=True)
                renders[part] = h.hexdigest()
        if sum(1 for _ in records(folder, name, out.name)) != sum(
            len(tasks(k)) for k in parts(name)
        ):
            raise ValueError("Partial model")
        model_id, rev = identity(name)
        data = dict(
            model=model_id,
            revision=rev,
            weights=hashes,
            tokenizer=p["tokenizer"],
            template=p["template"],
            renders=renders,
            plan=digest(plan()),
            sha256=file_hash(out),
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            vllm=vllm.__version__,
        )
        write_json(folder / (name + "-info.json"), data)
        os.replace(out, folder / (name + ".jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=RUNS)
    parser.add_argument("--worker", choices=ROSTER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    folder = args.out.resolve() / NAME
    state = folder / "manifest.json"
    spec = plan()
    if not args.worker:
        print(
            f"{len(ROSTER)} checkpoints, {planned_count():,} responses. Plan {digest(spec)}.",
            flush=True,
        )
    if args.worker and not args.run:
        parser.error("Worker requires --run")
    if not args.run and not args.verify:
        print("Dry plan. No model downloads or inference.")
        return
    if args.run and not state.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            parser.error("Existing folder with no plan")
        write_json(state, spec)
    if not state.exists() or json.loads(state.read_text()) != spec:
        parser.error("Different or missing plan")
    if args.worker:
        acquire(folder, args.worker)
        return
    infos = {}
    with ThreadPoolExecutor(1) as pool:
        for n, name in enumerate(ROSTER):
            if args.run and not (folder / (name + ".jsonl")).exists():
                later = next(
                    (
                        m
                        for m in ROSTER[n + 1 :]
                        if m != "sm_merge" and not (folder / (m + ".jsonl")).exists()
                    ),
                    None,
                )
                if later:
                    pool.submit(snapshot, later)
                print("Starting", name, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.evidence.run",
                        "--run",
                        "--worker",
                        name,
                        "--out",
                        str(folder.parent),
                    ],
                    cwd=ROOT.parents[1],
                    check=True,
                )
            infos[name] = check(folder, name)
            check_environment(infos)
            print("Validated", name, flush=True)
    print("All checkpoints validated.")


if __name__ == "__main__":
    main()
