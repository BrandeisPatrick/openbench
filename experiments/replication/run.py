"""Sample every released configuration once with auditable, uniquely seeded requests."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from . import design as d
from . import models
from .design import core

RAW = core.RUNS / d.NAME
PLAN = "plan.json"


def record_path(folder, m):
    return folder / (m + ".jsonl")


def records(folder, m, src=None):
    with (src or record_path(folder, m)).open(encoding="utf-8") as stream:
        for panel in d.PANELS:
            for i in d.order(panel):
                row = json.loads(next(stream, "null"))
                if not row or len(row) != 7 or row[:3] != [panel, i, d.seed(m, panel, i)]:
                    raise ValueError("Different seed or request")
                _, _, _, ni, no, stop, text = row
                if not (
                    0 < ni <= d.CONFIG["engine"]["max_model_len"] - d.LIMIT
                    and 0 < no <= d.LIMIT
                    and stop in ("stop", "length")
                    and isinstance(text, str)
                ):
                    raise ValueError("Malformed response")
                if stop == "length" and no != d.LIMIT:
                    raise ValueError("Unexpected truncation")
                yield row
        if stream.read():
            raise ValueError("Unplanned records")


def meta(name, row):
    pin = d.source(name)
    if row["model"] != d.identity(name) or row["plan"] != core.digest(d.plan()):
        raise ValueError("Wrong source or plan")
    if row["renders"] != d.INPUT_IDS or row["tokenizer"] != pin["files"]["tokenizer.json"]:
        raise ValueError("Input token IDs differ")
    if row["template"] != pin["files"]["chat_template.jinja"]:
        raise ValueError("Chat template changed")
    if name in d.PINS and row["weights"] != pin["weights"]:
        raise ValueError("Different released weights")
    if set(row["weights"]) != set(pin["weights"]):
        raise ValueError("Wrong weight list")
    for h in (row["sha256"], *row["weights"].values()):
        if len(h) != 64 or len(bytes.fromhex(h)) != 32:
            raise ValueError("Invalid file hash")
    if any(not row[k] for k in (*core.ENV, "tokenizers")):
        raise ValueError("Missing environment")


def check(folder, m):
    info = json.loads((folder / (m + "-info.json")).read_text())
    meta(m, info)
    if info["sha256"] != core.file_hash(record_path(folder, m)):
        raise ValueError("Changed archive")
    if sum(1 for _ in records(folder, m)) != sum(len(d.prompts(p)) for p in d.PANELS):
        raise ValueError("Missing responses")
    return info


def consistent(infos):
    core.check_environment(infos)
    if len({i["tokenizers"] for i in infos.values()}) != 1:
        raise ValueError("Tokenizers version changed")
    weights = [tuple(sorted(r["weights"].values())) for r in infos.values()]
    if len(set(weights)) != len(weights):
        raise ValueError("Duplicate whole weights")


def render(tokenizer, panel):
    @cache
    def text(s):
        t = tokenizer.apply_chat_template(
            [{"role": "user", "content": s}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            tools=None,
        )
        if s not in t or not t.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("Expected the full non-thinking prompt")
        return t

    return [text(d.prompts(panel)[i][-1]) for i in d.order(panel)]


def generate(f, m, panel, engine, tokenizer, params):
    texts = render(tokenizer, panel)
    ids = d.order(panel)
    digest = hashlib.sha256()
    for start in range(0, len(ids), d.CHUNK):
        group = ids[start : start + d.CHUNK]
        block = texts[start : start + d.CHUNK]
        settings = [params(**d.CONFIG["sampling"], seed=d.seed(m, panel, k)) for k in group]
        outputs = engine.generate(block, settings, use_tqdm=False)
        for i, t, row in zip(group, block, outputs, strict=True):
            if len(row.outputs) != 1:
                raise ValueError("Need exactly one response")
            pred = row.outputs[0]
            digest.update(json.dumps([i, t, list(row.prompt_token_ids)]).encode() + b"\n")
            record = [
                panel,
                i,
                d.seed(m, panel, i),
                len(row.prompt_token_ids),
                len(pred.token_ids),
                pred.finish_reason,
                pred.text,
            ]
            f.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
        f.flush()
        print("Generated", m, panel, start + len(group), "/", len(ids), flush=True)
    if digest.hexdigest() != d.INPUT_IDS[panel]:
        raise ValueError("Server token IDs failed preflight")
    return digest.hexdigest()


def acquire(folder, m):
    import tokenizers
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with tempfile.TemporaryDirectory(prefix="rewrite-") as tmpdir:
        path, hashes = models.prepare(m, Path(tmpdir))
        tok = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        template = hashlib.sha256(tok.chat_template.encode()).hexdigest()
        tokenizer = core.file_hash(path / "tokenizer.json")
        pin = d.source(m)["files"]
        if template != pin["chat_template.jinja"] or tokenizer != pin["tokenizer.json"]:
            raise ValueError("Unverified input assets")
        print("Verified weights", m, flush=True)
        engine = LLM(model=str(path), **d.CONFIG["engine"])
        tmp = folder / (m + ".part")
        with tmp.open("w", encoding="utf-8") as fp:
            renders = {p: generate(fp, m, p, engine, tok, SamplingParams) for p in d.PANELS}
        for _ in records(folder, m, tmp):
            pass
        info = dict(
            model=d.identity(m),
            plan=core.digest(d.plan()),
            weights=hashes,
            template=template,
            tokenizer=tokenizer,
            renders=renders,
            sha256=core.file_hash(tmp),
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            vllm=vllm.__version__,
            transformers=transformers.__version__,
            tokenizers=tokenizers.__version__,
        )
        meta(m, info)
        core.write_json(folder / (m + "-info.json"), info)
        os.replace(tmp, record_path(folder, m))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--worker", choices=d.MEMBERS, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=core.RUNS)
    args = parser.parse_args()
    if args.worker and not args.run:
        parser.error("Worker requires --run")
    if not args.worker:
        print(
            len(d.MEMBERS),
            "configurations,",
            d.count(),
            "openings. Plan",
            core.digest(d.plan()),
            flush=True,
        )
    if not (args.run or args.verify):
        return
    folder = args.out.resolve() / d.NAME
    plan = folder / PLAN
    if args.run and not plan.exists():
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            parser.error("Not a fresh folder")
        core.write_json(plan, d.plan())
    if not plan.exists() or json.loads(plan.read_text()) != d.plan():
        parser.error("Incompatible plan")
    if args.worker:
        acquire(folder, args.worker)
        return
    checked = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j, m in enumerate(d.MEMBERS):
            if args.run and not record_path(folder, m).exists():
                nxt = next(
                    (
                        member
                        for member in d.MEMBERS[j + 1 :]
                        if member in d.PINS and not record_path(folder, member).exists()
                    ),
                    None,
                )
                if nxt:
                    pool.submit(models.download, nxt)
                print("Starting", m, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.replication.run",
                        "--run",
                        "--worker",
                        m,
                        "--out",
                        str(folder.parent),
                    ],
                    check=True,
                    cwd=d.ROOT.parents[1],
                    env={
                        **os.environ,
                        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                        "TOKENIZERS_PARALLELISM": "false",
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    },
                )
            checked[m] = check(folder, m)
            consistent(checked)
            print("Validated", m, flush=True)
    print("All 30 replication configurations validated.", flush=True)


if __name__ == "__main__":
    main()
