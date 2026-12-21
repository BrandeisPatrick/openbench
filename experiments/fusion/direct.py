"""Exploratory direct-answer extension. Keeps the original three-form run immutable."""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import fmean

from . import pilot
from .measure import DRAWS, grade, paired_interval, requests

MODELS = pilot.MODELS["4b"]
ROOT = pilot.ROOT.parents[1]
RUN_NAME = "fusion-4b-direct"


def schedule():
    jobs = []
    for r in requests(pilot.QUESTIONS):
        if r["form"] != "plain":
            continue
        text = r["prompt"].removesuffix(" You may show your work before the requested answer.")
        if text == r["prompt"]:
            raise ValueError("Missing shared prompt boundary")
        jobs.append(
            dict(
                r,
                form="direct",
                prompt=text + " Use exactly one nonempty line in total.",
                seed=r["seed"] + 30,
            )
        )
    random.Random(60912).shuffle(jobs)
    return jobs


def manifest():
    return dict(
        study=RUN_NAME,
        primary=pilot.manifest("4b"),
        extension_sha=pilot.digest(Path(__file__).read_bytes()),
        requests_sha=pilot.digest(json.dumps(schedule(), sort_keys=True).encode()),
    )


def evaluate(rows, name):
    index = {(r["id"], r["draw"]): r for r in schedule()}
    truth = {q["id"]: q["answer"] for q in pilot.QUESTIONS}
    grouped = {q: [] for q in truth}
    for row in rows:
        req = index.pop((row["id"], row["draw"]), None)
        if not req or any(row.get(k) != v for k, v in req.items()):
            raise ValueError("Duplicate, unexpected or mismatched direct trial")
        if (
            row["model"] != MODELS[name]["id"]
            or row["revision"] != MODELS[name]["sha"]
            or row["finish"] not in {"stop", "length"}
            or row["prompt"] not in row["rendered_prompt"]
            or not (0 <= row["completion_tokens"] <= pilot.PARAMS["max_tokens"])
        ):
            raise ValueError("Mismatched checkpoint or output")
        data = grade(dict(row, form="plain"), truth[row["id"]])
        one = sum(bool(line.strip()) for line in row["text"].splitlines()) == 1
        grouped[row["id"]].append(
            dict(
                correct=int(data["correct"]),
                compliance=int(data["result_line"] and one),
                joint=int(data["result_line"] and one and data["correct"]),
                extra_lines=int(not one and bool(row["text"].strip())),
                capped=int(data["capped"]),
                tokens=data["tokens"],
                parsed=int(data["parsed"]),
            )
        )
    if index:
        raise ValueError("Missing direct trials")
    return {i: {k: fmean(r[k] for r in items) for k in items[0]} for i, items in grouped.items()}


def infer(name, folder):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    src = MODELS[name]
    tok = AutoTokenizer.from_pretrained(src["id"], revision=src["sha"], trust_remote_code=False)
    if pilot.digest(tok.chat_template.encode()) != src["chat_template_sha256"]:
        raise ValueError("Chat template mismatch")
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
    jobs = schedule()
    rows = []
    for pos in range(0, len(jobs), 32):
        batch = jobs[pos : pos + 32]
        prompts = [pilot.render(tok, r) for r in batch]
        params = [SamplingParams(**pilot.PARAMS, seed=r["seed"]) for r in batch]
        answers = llm.generate(prompts, params, use_tqdm=False)
        for req, prompt, reply in zip(batch, prompts, answers, strict=True):
            out = reply.outputs[0]
            rows.append(
                dict(
                    **req,
                    model=src["id"],
                    revision=src["sha"],
                    rendered_prompt=prompt,
                    prompt_tokens=len(reply.prompt_token_ids),
                    completion_tokens=len(out.token_ids),
                    finish=out.finish_reason,
                    text=out.text,
                    vllm=vllm.__version__,
                    transformers=transformers.__version__,
                    torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0),
                    cuda=torch.version.cuda,
                )
            )
        print(name, len(rows), "of", len(jobs), flush=True)
    evaluate(rows, name)
    tmp = folder / (name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, folder / (name + ".jsonl"))


def direct_comparison(original, direct):
    if original.keys() != direct.keys():
        raise ValueError("Models differ")
    results = {}
    for name, table in original.items():
        if table.keys() != direct[name].keys():
            raise ValueError("Questions differ")
        diffs = {"no_report_work_cost": [], "direct_report_cost": [], "interaction": []}
        for i in sorted(table):
            p = table[i]["plain_correct"]
            f = table[i]["footer_correct"]
            k = table[i]["compact_correct"]
            d = direct[name][i]["correct"]
            diffs["no_report_work_cost"].append(p - d)
            diffs["direct_report_cost"].append(d - k)
            diffs["interaction"].append((p - f) - (d - k))
        results[name] = {k: paired_interval(v) for k, v in diffs.items()}
    return results


def load_direct(folder):
    if json.loads((folder / "manifest.json").read_text()) != manifest():
        raise ValueError("Direct manifest mismatch")
    tables = {}
    versions = set()
    for name in MODELS:
        rows = [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]
        tables[name] = evaluate(rows, name)
        versions.update(
            tuple(r[k] for k in ("vllm", "transformers", "torch", "cuda", "gpu")) for r in rows
        )
    if len(versions) != 1:
        raise ValueError("Runtime mismatch")
    stats = {
        name: {k: fmean(r[k] for r in t.values()) for k in next(iter(t.values()))}
        for name, t in tables.items()
    }
    return tables, stats, versions.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--worker", choices=list(MODELS), help=argparse.SUPPRESS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    folder = args.out.resolve() / RUN_NAME
    m = folder / "manifest.json"
    if args.worker:
        if not args.run or not m.is_file() or json.loads(m.read_text()) != manifest():
            p.error("Use --run from the parent")
        infer(args.worker, folder)
        return
    print(
        f"Direct extension: {len(pilot.QUESTIONS)} items x {DRAWS} samples x {len(MODELS)} models, "
        f"{len(schedule()) * len(MODELS)} requests",
        flush=True,
    )
    if not (args.run or args.score_only):
        print("Dry plan. No model access.")
        return
    if args.run:
        folder.mkdir(parents=True, exist_ok=True)
        if not m.exists() and not any(folder.iterdir()):
            m.write_text(json.dumps(manifest(), indent=2) + "\n")
        if not m.exists() or json.loads(m.read_text()) != manifest():
            p.error("Existing files lack matching provenance. Use a clean --out directory.")
        for name in MODELS:
            if not (folder / (name + ".jsonl")).exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "experiments.fusion.direct",
                        "--out",
                        str(args.out.resolve()),
                        "--run",
                        "--worker",
                        name,
                    ],
                    cwd=ROOT,
                    check=True,
                )
    tables, stats, _ = load_direct(folder)
    for name, value in [("item_scores", tables), ("summary", stats)]:
        (folder / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
