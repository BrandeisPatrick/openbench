"""Separate, resumable follow-up. Acquire the writing jobs before their readers."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .. import models, run
from . import design as d


def records(folder, job, source=None):
    kind = job.split("-")[0]
    limit = d.LIMIT[kind]
    with (source or folder / (job + ".jsonl")).open(encoding="utf-8") as f:
        for i in d.order(job):
            row = json.loads(next(f, "null"))
            if not row or len(row) != 6 or row[:2] != [i, d.seed(job, i)]:
                raise ValueError("Unexpected index or seed " + job)
            _, _, nt, no, stop, text = row
            if not (0 < nt <= run.ENGINE["max_model_len"] - limit and 0 < no <= limit):
                raise ValueError("Invalid token counts " + job)
            if stop not in ("stop", "length") or not isinstance(text, str):
                raise ValueError("Invalid output " + job)
            if stop == "length" and no != limit:
                raise ValueError("Incorrect cap " + job)
            yield row
        if f.read():
            raise ValueError("Extra records " + job)


def check(folder, job):
    kind, name = job.split("-")
    source = models.PINS[name]
    info = json.loads((folder / (job + "-info.json")).read_text())
    if (
        info["plan"] != run.digest(d.plan())
        or info["job"] != job
        or info["sha256"] != run.file_hash(folder / (job + ".jsonl"))
        or info["source"] != source
        or not all(info[k] for k in run.ENV)
        or not re.fullmatch("[0-9a-f]{64}", info["render"])
    ):
        raise ValueError("Metadata or data mismatch " + job)
    expected = {}
    if kind == "read":
        expected = {
            w: run.file_hash(folder / ("write-" + w + ".jsonl")) for w in d.WRITERS[name[:2]]
        }
    if expected != info["writers"]:
        raise ValueError("Different draft sources " + job)
    if sum(1 for _ in records(folder, job)) != d.size(job):
        raise ValueError("Incomplete job " + job)
    return info


def validate(infos):
    if len({tuple(item[k] for k in run.ENV) for item in infos.values()}) != 1:
        raise ValueError("Runtime mismatch")
    by_group = {}
    for job, meta in infos.items():
        kind, model = job.split("-")
        key = kind, model[:2]
        if by_group.setdefault(key, meta["render"]) != meta["render"]:
            raise ValueError("Prompt or token IDs differ within group " + job)


def load_drafts(folder, name):
    values, writers = {}, {}
    for writer in d.WRITERS[name[:2]]:
        key = "write-" + writer
        writers[writer] = check(folder, key)["sha256"]
        values[writer] = [""] * d.size(key)
        for i, _, _, _, _, text in records(folder, key):
            values[writer][i] = text
    return values, writers


def infer(folder, job):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    kind, name = job.split("-")
    drafts, writers = load_drafts(folder, name) if kind == "read" else ({}, {})
    source = models.PINS[name]
    path = str(models.verified(name))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if hashlib.sha256(tok.chat_template.encode()).hexdigest() != source["template"]:
        raise ValueError("Unexpected template")
    opt = {"language_model_only": True} if name.startswith("q9") else {}
    engine = LLM(model=path, **run.ENGINE, **opt)
    tmp = folder / (job + ".part")
    checksum = hashlib.sha256()
    with tmp.open("w", encoding="utf-8") as f:
        for start in range(0, d.size(job), run.CHUNK):
            ids = d.order(job)[start : start + run.CHUNK]
            texts = [
                d.write_prompt(d.panel("write")[i])
                if kind == "write"
                else d.read_prompt(name[:2], i, drafts)
                for i in ids
            ]
            rendered = [
                tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tools=None,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for prompt in texts
            ]
            sampling = [
                SamplingParams(
                    **run.SAMPLING,
                    seed=d.seed(job, i),
                    max_tokens=d.LIMIT[kind],
                    stop_token_ids=models.STOPS[name[:2]],
                )
                for i in ids
            ]
            outputs = engine.generate(rendered, sampling, use_tqdm=False)
            for i, original, text, pred in zip(ids, texts, rendered, outputs, strict=True):
                if original not in text:
                    raise ValueError("Missing prompt or altered draft")
                checksum.update(json.dumps([i, text, list(pred.prompt_token_ids)]).encode() + b"\n")
                answer = pred.outputs[0]
                row = [
                    i,
                    d.seed(job, i),
                    len(pred.prompt_token_ids),
                    len(answer.token_ids),
                    answer.finish_reason,
                    answer.text,
                ]
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            print("Generated", job, start + len(ids), "/", d.size(job), flush=True)
    if sum(1 for _ in records(folder, job, tmp)) != d.size(job):
        raise ValueError("Incomplete job")
    run.write_json(
        folder / (job + "-info.json"),
        dict(
            job=job,
            plan=run.digest(d.plan()),
            source=source,
            writers=writers,
            sha256=run.file_hash(tmp),
            render=checksum.hexdigest(),
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            vllm=vllm.__version__,
            transformers=transformers.__version__,
        ),
    )
    os.replace(tmp, folder / (job + ".jsonl"))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    action = arg.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--verify", action="store_true")
    arg.add_argument("--out", type=Path, default=run.RUNS)
    arg.add_argument("--worker", choices=d.JOBS, help=argparse.SUPPRESS)
    args = arg.parse_args()
    folder = args.out.resolve() / d.NAME
    spec = d.plan()
    if args.worker and not args.run:
        arg.error("Worker requires --run")
    if not args.worker:
        print(
            len(d.JOBS),
            "jobs,",
            f"{sum(spec['jobs'].values()):,}",
            "new completions.",
            run.digest(spec),
            flush=True,
        )
    if not (args.run or args.verify):
        return
    state = folder / "drafts-plan.json"
    if args.run and not state.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            arg.error("Existing data without a plan")
        run.write_json(state, spec)
    if not state.exists() or json.loads(state.read_text()) != spec:
        arg.error("Different plan")
    if args.worker:
        infer(folder, args.worker)
        return
    infos = {}
    for job in d.JOBS:
        if args.run and not (folder / (job + ".jsonl")).exists():
            print("Starting", job, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.evidence.drafts.run",
                    "--run",
                    "--worker",
                    job,
                    "--out",
                    str(folder.parent),
                ],
                check=True,
                cwd=d.ROOT.parents[2],
            )
        infos[job] = check(folder, job)
        validate(infos)
        print("Validated", job, flush=True)
    print("All draft and reader jobs validated.", flush=True)


if __name__ == "__main__":
    main()
