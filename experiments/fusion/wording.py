"""Post hoc check of one minimal edit to the direct prompt. Separate raw folder and seeds."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import direct, pilot

NAME = "fusion-4b-wording"
OLD = "End with a separate line containing"
NEW = "Your entire response must be a single line containing"


def schedule():
    jobs = []
    for row in direct.schedule():
        if row["prompt"].count(OLD) != 1:
            raise ValueError("Unexpected direct wording")
        jobs.append(
            dict(
                row,
                prompt=row["prompt"].replace(OLD, NEW),
                seed=row["seed"] + 10,
                variant="explicit",
            )
        )
    return jobs


def manifest():
    return dict(
        study=NAME,
        direct=direct.manifest(),
        runner=pilot.digest(Path(__file__).read_bytes()),
        requests_sha=pilot.digest(json.dumps(schedule(), sort_keys=True).encode()),
    )


def score(rows, name):
    requested = {(r["id"], r["draw"]): r for r in schedule()}
    originals = {(r["id"], r["draw"]): r for r in direct.schedule()}
    comparable = []
    for r in rows:
        ix = r["id"], r["draw"]
        req = requested.pop(ix, None)
        if (
            not req
            or any(r.get(k) != v for k, v in req.items())
            or req["prompt"] not in r["rendered_prompt"]
        ):
            raise ValueError("Wrong or duplicate wording-check request")
        # Use exactly the direct scorer after checking the changed request. Raw rows stay intact.
        ref = originals[ix]
        comparable.append(
            {
                **r,
                **ref,
                "rendered_prompt": r["rendered_prompt"].replace(req["prompt"], ref["prompt"]),
            }
        )
    return direct.evaluate(comparable, name)


def worker(name, folder):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    src = direct.MODELS[name]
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
    for offset in range(0, len(jobs), 32):
        batch = jobs[offset : offset + 32]
        prompts = [pilot.render(tok, r) for r in batch]
        replies = llm.generate(
            prompts, [SamplingParams(**pilot.PARAMS, seed=r["seed"]) for r in batch], use_tqdm=False
        )
        for req, prompt, reply in zip(batch, prompts, replies, strict=True):
            y = reply.outputs[0]
            rows.append(
                dict(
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
                    gpu=torch.cuda.get_device_name(0),
                    cuda=torch.version.cuda,
                )
            )
        print(name, len(rows), flush=True)
    score(rows, name)
    temp = folder / (name + ".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(temp, folder / (name + ".jsonl"))


def collect(folder):
    if json.loads((folder / "manifest.json").read_text()) != manifest():
        raise ValueError("Wrong wording manifest")
    tables = {}
    versions = set()
    for name in direct.MODELS:
        rows = [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]
        tables[name] = score(rows, name)
        versions.update(
            tuple(r[k] for k in ("vllm", "transformers", "torch", "cuda", "gpu")) for r in rows
        )
    if len(versions) != 1:
        raise ValueError("Inconsistent environment")
    stats = {
        m: {k: round(sum(r[k] for r in t.values()) * pilot.DRAWS) for k in next(iter(t.values()))}
        for m, t in tables.items()
    }
    return tables, stats, versions.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", choices=list(direct.MODELS), help=argparse.SUPPRESS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    folder = direct.ROOT / "runs" / NAME
    if not (a.run or a.score_only):
        print(len(schedule()) * len(direct.MODELS), "requests. No model access.")
        return
    if a.run:
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / "manifest.json"
        if not any(folder.iterdir()):
            path.write_text(json.dumps(manifest(), indent=2) + "\n")
        if json.loads(path.read_text()) != manifest():
            p.error("Mismatched wording manifest")
        if a.worker:
            worker(a.worker, folder)
            return
        for name in direct.MODELS:
            if not (folder / (name + ".jsonl")).exists():
                subprocess.run(
                    [sys.executable, "-m", "experiments.fusion.wording", "--run", "--worker", name],
                    cwd=direct.ROOT,
                    check=True,
                )
    tables, stats, _ = collect(folder)
    for filename, data in (("item_scores", tables), ("summary", stats)):
        (folder / (filename + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
