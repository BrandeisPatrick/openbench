"""Prospective black-box measurement of natural response openings on a single GPU."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from experiments.transfer.weights import build_merge

from .. import models, run
from . import design as d


def source(name):
    return models.PINS["sm_math" if name == "sm_merge" else name]


def records(folder, name, path=None):
    target = path or folder / ("route-" + name + ".jsonl")
    with target.open(encoding="utf-8") as f:
        for part in d.parts(name):
            for i in d.schedule(part):
                row = json.loads(next(f, "null"))
                if not row or len(row) != 7 or row[:3] != [part, i, d.seed(name, part, i)]:
                    raise ValueError("Wrong panel, item or seed " + name)
                if not (
                    0 < row[3] <= run.ENGINE["max_model_len"] - d.LIMIT
                    and 0 < row[4] <= d.LIMIT
                    and row[5] in ("stop", "length")
                    and isinstance(row[6], str)
                ):
                    raise ValueError("Invalid response " + name)
                if row[5] == "length" and row[4] != d.LIMIT:
                    raise ValueError("Unexpected limit")
                yield row
        if f.read():
            raise ValueError("Unexpected extra response")


def check_meta(name, info):
    pin = source(name)
    if info["identity"] != list(models.identity(name)) or info["plan"] != run.digest(d.plan()):
        raise ValueError("Revision mismatch")
    if info["template"] != pin["template"] or info["tokenizer"] != pin["tokenizer"]:
        raise ValueError("Changed chat rendering")
    if name != "sm_merge" and info["weights"] != pin["weights"]:
        raise ValueError("Changed model files")
    if set(info["weights"]) != set(pin["weights"]) or set(info["renders"]) != set(d.parts(name)):
        raise ValueError("Incomplete files or panels")
    for sig in [info["sha256"], *info["weights"].values(), *info["renders"].values()]:
        if len(sig) != 64 or len(bytes.fromhex(sig)) != 32:
            raise ValueError("Expected SHA256 hash")


def check(folder, name):
    info = json.loads((folder / ("route-" + name + "-info.json")).read_text())
    check_meta(name, info)
    if run.file_hash(folder / ("route-" + name + ".jsonl")) != info["sha256"]:
        raise ValueError("Data checksum mismatch " + name)
    if sum(1 for _ in records(folder, name)) != sum(len(d.prompts(k)) for k in d.parts(name)):
        raise ValueError("Incomplete outputs")
    return info


def acquire(folder, name):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pin = source(name)
    with tempfile.TemporaryDirectory(prefix="openings-") as tmpdir:
        if name == "sm_merge":
            path, weights = build_merge(Path(tmpdir) / "merge")
        else:
            path, weights = models.verified(name), pin["weights"]
        tok = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        if (
            hashlib.sha256(tok.chat_template.encode()).hexdigest() != pin["template"]
            or run.file_hash(path / "tokenizer.json") != pin["tokenizer"]
        ):
            raise ValueError("Unexpected tokenizer")
        options = {"language_model_only": True} if name.startswith("q9") else {}
        engine = LLM(model=str(path), **run.ENGINE, **options)
        tmp = folder / ("route-" + name + ".part")
        digests = {}
        with tmp.open("w", encoding="utf-8") as f:
            for p in d.parts(name):
                inputs = d.prompts(p)
                schedule = d.schedule(p)
                sha = hashlib.sha256()
                texts = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": inputs[i][-1]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                        tools=None,
                    )
                    for i in schedule
                ]
                params = [
                    SamplingParams(
                        **run.SAMPLING,
                        max_tokens=d.LIMIT,
                        stop_token_ids=models.STOPS[name[:2]],
                        seed=d.seed(name, p, i),
                    )
                    for i in schedule
                ]
                outputs = engine.generate(texts, params, use_tqdm=False)
                for x, t, out in zip(schedule, texts, outputs, strict=True):
                    if inputs[x][-1] not in t:
                        raise ValueError("Missing prompt")
                    pred = out.outputs[0]
                    sha.update(json.dumps([x, t, list(out.prompt_token_ids)]).encode() + b"\n")
                    f.write(
                        json.dumps(
                            [
                                p,
                                x,
                                d.seed(name, p, x),
                                len(out.prompt_token_ids),
                                len(pred.token_ids),
                                pred.finish_reason,
                                pred.text,
                            ],
                            separators=(",", ":"),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                digests[p] = sha.hexdigest()
                print("Generated", name, p, len(schedule), flush=True)
        if sum(1 for _ in records(folder, name, tmp)) != sum(
            len(d.prompts(k)) for k in d.parts(name)
        ):
            raise ValueError("Missing rows")
        info = dict(
            plan=run.digest(d.plan()),
            identity=list(models.identity(name)),
            weights=weights,
            template=pin["template"],
            tokenizer=pin["tokenizer"],
            renders=digests,
            sha256=run.file_hash(tmp),
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            vllm=vllm.__version__,
            transformers=transformers.__version__,
        )
        run.write_json(folder / ("route-" + name + "-info.json"), info)
        os.replace(tmp, folder / ("route-" + name + ".jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--worker", choices=d.MEMBERS, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=run.RUNS)
    args = parser.parse_args()
    if args.worker and not args.run:
        parser.error("Worker requires --run")
    base = args.out.resolve()
    folder = base / d.NAME
    manifest = folder / "route-plan.json"
    if not args.worker:
        print(
            len(d.MEMBERS),
            "configurations,",
            d.count(),
            "fresh openings. Plan",
            run.digest(d.plan()),
            flush=True,
        )
    if not (args.run or args.verify):
        return
    if args.run and not manifest.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            parser.error("Unexpected data without a protocol")
        run.write_json(manifest, d.plan())
    if not manifest.exists() or json.loads(manifest.read_text()) != d.plan():
        parser.error("Missing or incompatible plan")
    if args.worker:
        acquire(folder, args.worker)
        return
    infos = {}
    for name in d.MEMBERS:
        if args.run and not (folder / ("route-" + name + ".jsonl")).exists():
            print("Starting", name, flush=True)
            env = {
                **os.environ,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.evidence.routing.run",
                    "--run",
                    "--worker",
                    name,
                    "--out",
                    str(base),
                ],
                cwd=d.ROOT.parents[2],
                env=env,
                check=True,
            )
        infos[name] = check(folder, name)
        run.check_environment(infos)
        print("Validated", name, flush=True)
    print("All natural openings validated.", flush=True)


if __name__ == "__main__":
    main()
