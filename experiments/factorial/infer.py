"""Offline generation on one GPU. No API calls to any model or provider."""

import importlib.metadata
import time

from . import design as d
from . import inputs
from .grades import classify
from .mask import roster


def runtime():
    import torch

    return dict(
        gpu=torch.cuda.get_device_name(),
        libraries={
            x: importlib.metadata.version(x)
            for x in ("torch", "vllm", "transformers", "tokenizers")
        },
    )


def checkpoints():
    parent = inputs.model_path("qwen")
    judge = inputs.model_path("judge")
    inputs.check_tokenizers(inputs.tokenizer(parent), inputs.tokenizer(judge))
    print("Verified model files and all tokenizer fixtures", flush=True)


def work(root, phase):
    if phase == "dev":
        return [("dev", d.schedule("dev"))]
    if phase == "train":
        return [("train", d.schedule("train"))]
    if phase == "evaluate":
        return [(k, d.schedule(k)) for k in d.CHECKS] + [
            (k, d.schedule("model", i)) for i, k in enumerate(roster(root))
        ]
    raise ValueError("Unexpected phase")


def generate_rows(model, jobs, tokens, name, adapter):
    from vllm import SamplingParams

    temperature = d.SHIFT if name == "temperature" else d.TEMP
    for offset in range(0, len(jobs), d.CHUNK):
        chunk = jobs[offset : offset + d.CHUNK]
        req = [{"prompt_token_ids": tokens[p, form]} for p, form, _, _ in chunk]
        args = [
            SamplingParams(
                seed=seed,
                temperature=temperature,
                top_p=1.0,
                top_k=-1,
                max_tokens=d.CAP,
                stop_token_ids=list(d.STOPS),
                n=1,
            )
            for _, _, _, seed in chunk
        ]
        answers = model.generate(req, args, use_tqdm=False, lora_request=adapter)
        for job, prompt, resp in zip(chunk, req, answers, strict=True):
            if list(resp.prompt_token_ids) != prompt["prompt_token_ids"] or len(resp.outputs) != 1:
                raise ValueError("Prompt or draw count changed")
            a = resp.outputs[0]
            p, form, b, seed = job
            ids = list(a.token_ids)
            row = dict(
                id=p,
                form=form,
                draw=b,
                seed=seed,
                text=a.text,
                stop=a.finish_reason,
                n=len(ids),
                **{"in": len(resp.prompt_token_ids)},
            )
            if name == "train":
                row["ids"] = ids
            yield row


def generate(root, phase):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    path = inputs.model_path("qwen")
    tokens = inputs.prompts(inputs.tokenizer(path))
    opt = dict(d.ENGINE)
    if phase == "evaluate":
        opt.update(enable_lora=True, max_lora_rank=d.RANK, max_loras=1, max_cpu_loras=2)
    model = LLM(model=str(path), **opt)
    meta = runtime()
    for i, (name, jobs) in enumerate(work(root, phase)):
        adapter = None
        info = dict(runtime=meta, inputs=d.digest([tokens[p, f] for p, f, _, _ in jobs]))
        if phase == "evaluate" and name not in d.CHECKS:
            w = root / "adapters" / name
            hashes = d.read(root / "fits" / (name + ".json"))["weights"]
            if {k: d.file_hash(w / k) for k in hashes} != hashes:
                raise ValueError("Mismatched adapter weights")
            adapter = LoRARequest(name, i + 1, str(w.resolve()))
            info["adapter"] = hashes
        start = time.monotonic()

        def produce(jobs=jobs, name=name, adapter=adapter):
            return generate_rows(model, jobs, tokens, name, adapter)

        inputs.record(root, name, jobs, False, produce, info)
        print(
            "Generated",
            phase,
            i + 1,
            "draws",
            len(jobs),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )


def judge_rows(model, tok, source):
    from vllm import SamplingParams

    for offset in range(0, len(source), d.CHUNK):
        chunk = source[offset : offset + d.CHUNK]
        req = [{"prompt_token_ids": inputs.judge_prompt(tok, x)} for x in chunk]
        args = SamplingParams(
            temperature=0, max_tokens=1, allowed_token_ids=list(d.JUDGE_IDS.values()), seed=2763
        )
        scores = model.generate(req, args, use_tqdm=False)
        for x, prompt, resp in zip(chunk, req, scores, strict=True):
            if list(resp.prompt_token_ids) != prompt["prompt_token_ids"] or len(resp.outputs) != 1:
                raise ValueError("Different judge input")
            result = list(resp.outputs[0].token_ids)
            if len(result) != 1 or result[0] not in d.JUDGE_IDS.values():
                raise ValueError("Unresolved AI grade")
            answer = inputs.PROBLEMS[x["id"]].answer
            m, c, v = classify(x["text"], answer)
            yield dict(
                **x,
                m=m,
                c=c,
                v=v,
                j=int(result[0] == d.JUDGE_IDS["Yes"]),
                judge_in=len(resp.prompt_token_ids),
            )


def judge(root, phase):
    from vllm import LLM

    path = inputs.model_path("judge")
    tok = inputs.tokenizer(path)
    model = LLM(model=str(path), **d.ENGINE)
    meta = runtime()
    for i, (name, jobs) in enumerate(work(root, phase)):
        raw = inputs.verify(root, name, jobs)
        start = time.monotonic()

        def produce(raw=raw):
            return judge_rows(model, tok, raw)

        inputs.record(root, name, jobs, True, produce, dict(runtime=meta))
        print(
            "Graded",
            phase,
            i + 1,
            "draws",
            len(jobs),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
