"""Repeat fixed inputs with A, B and C as the only possible next tokens."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

from .. import models, probes, run
from ..drafts import design as d
from ..drafts import run as acquisition

ROOT = Path(__file__).resolve().parent
NAME = "evidence-choices-v1"
LABELS = "ABC"
MEMBERS = ("q4_mix", "q4_mopd", "q8_mix", "q8_mopd", "q9_mix", "q9_mopd", "ol_sft", "ol_dpo")
PANELS = ("test", "draft")


@cache
def schedule(name, part, all_ids=False):
    if name not in MEMBERS or part not in PANELS:
        raise ValueError("Unknown checkpoint or panel")
    if part == "draft":
        return d.order("read-" + name)
    return tuple(
        i for i in probes.schedule("test") if all_ids or probes.tasks("test")[i].case.slot < 4
    )


def seed(name, part, i):
    return models.seed(name, "test", i) if part == "test" else d.seed("read-" + name, i)


def question(part, i):
    return probes.tasks("test")[i] if part == "test" else d.panel("read")[i % len(d.panel("read"))]


@cache
def plan():
    return dict(
        name=NAME,
        reference_plans=[run.digest(run.plan()), run.digest(d.plan())],
        model_order=list(MEMBERS),
        size={m: {p: len(schedule(m, p)) for p in PANELS} for m in MEMBERS},
        allowed_characters=LABELS,
        max_tokens=1,
        inputs={k: run.file_hash(ROOT / k) for k in ("protocol.md", "run.py", "statistics.py")},
    )


def sources(base, name):
    original = run.check(base / run.NAME, name)
    reader = acquisition.check(base / d.NAME, "read-" + name)
    info = {p: original[p] for p in run.ENV}
    if any(info[k] != reader[k] for k in run.ENV):
        raise ValueError("Environment mismatch")
    return dict(
        source=models.PINS[name],
        original=original["sha256"],
        reader=reader["sha256"],
        writers=reader["writers"],
        renders={"test": original["renders"]["test"], "draft": reader["render"]},
        **info,
    )


def letters(tokenizer):
    ids = []
    for label in LABELS:
        tokens = tokenizer.encode(label, add_special_tokens=False)
        if len(tokens) != 1 or tokenizer.decode(tokens) != label:
            raise ValueError("Each bare letter must round-trip to a single token")
        ids.extend(tokens)
    if len(set(ids)) != 3 or any(i in tokenizer.all_special_ids for i in ids):
        raise ValueError("Need three distinct ordinary token IDs")
    return ids


def records(folder, name, file=None):
    with (file or folder / ("choice-" + name + ".jsonl")).open() as stream:
        for part in PANELS:
            for i in schedule(name, part):
                row = json.loads(next(stream, "null"))
                if not row or len(row) != 6 or row[:3] != [part, i, seed(name, part, i)]:
                    raise ValueError("Unmatched choice")
                if not (0 < row[3] < 2048 and isinstance(row[4], int) and row[5] in tuple(LABELS)):
                    raise ValueError("Unexpected letter or token count")
                yield row
        if stream.read():
            raise ValueError("Extra responses")


def check(base, name):
    folder = base / NAME
    data = json.loads((folder / ("choice-" + name + "-info.json")).read_text())
    if (
        data["plan"] != run.digest(plan())
        or data["checkpoint"] != name
        or data["matched"] != sources(base, name)
        or data["sha256"] != run.file_hash(folder / ("choice-" + name + ".jsonl"))
        or len(data["token_ids"]) != 3
        or len(set(data["token_ids"])) != 3
    ):
        raise ValueError("Mismatched sources")
    for _, _, _, _, token, label in records(folder, name):
        if data["token_ids"][LABELS.index(label)] != token:
            raise ValueError("Unexpected token")
    return data


def hash_inputs(checks, params, outputs, tokenizer):
    """Reconstruct the original full input digest, including slots omitted from this rerun.

    Use the server's actual token IDs for every presented input. The excluded half is
    tokenized locally to verify alignment with the archived full-panel digest.
    """
    missing = [s for i, s in params if i not in outputs]
    other = {}
    if missing:
        for add in checks:
            tokens = tokenizer(missing, add_special_tokens=add)["input_ids"]
            other[add] = iter(tokens)
    for idx, text in params:
        for add, h in checks.items():
            ids = list(outputs[idx].prompt_token_ids) if idx in outputs else next(other[add])
            h.update(json.dumps([idx, text, ids]).encode() + b"\n")


def acquire(base, name):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    folder = base / NAME
    matched = sources(base, name)
    drafts, refs = acquisition.load_drafts(base / d.NAME, name)
    runtime = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        transformers=transformers.__version__,
    )
    if refs != matched["writers"] or any(matched[k] != runtime[k] for k in run.ENV):
        raise ValueError("Runtime or calculation mismatch")
    path = str(models.verified(name))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if hashlib.sha256(tok.chat_template.encode()).hexdigest() != matched["source"]["template"]:
        raise ValueError("Unexpected template")
    ids = letters(tok)
    opts = {"language_model_only": True} if name.startswith("q9") else {}
    engine = LLM(model=path, **run.ENGINE, **opts)
    tmp = folder / ("choice-" + name + ".part")
    with tmp.open("w", encoding="utf-8") as out:
        for part in PANELS:
            full = schedule(name, part, True)
            wanted = set(schedule(name, part))
            checks = {add: hashlib.sha256() for add in (False, True)}
            completed = 0
            for offset in range(0, len(full), run.CHUNK):
                inputs = []
                for i in full[offset : offset + run.CHUNK]:
                    prompt = (
                        question(part, i).prompt()
                        if part == "test"
                        else d.read_prompt(name[:2], i, drafts)
                    )
                    rendered = tok.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tools=None,
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    inputs.append((i, rendered))
                index = [i for i, _ in inputs if i in wanted]
                prompts = [s for i, s in inputs if i in wanted]
                sampling = [
                    SamplingParams(
                        **run.SAMPLING,
                        seed=seed(name, part, i),
                        max_tokens=1,
                        stop_token_ids=models.STOPS[name[:2]],
                        allowed_token_ids=list(ids),
                    )
                    for i in index
                ]
                batch = engine.generate(prompts, sampling, use_tqdm=False) if prompts else []
                generated = dict(zip(index, batch, strict=True))
                hash_inputs(checks, inputs, generated, tok)
                for i, pred in generated.items():
                    ans = pred.outputs[0]
                    tokens = list(ans.token_ids)
                    if (
                        len(tokens) != 1
                        or tokens[0] not in ids
                        or LABELS[ids.index(tokens[0])] != ans.text
                    ):
                        raise ValueError("Expected one allowed letter")
                    row = [
                        part,
                        i,
                        seed(name, part, i),
                        len(pred.prompt_token_ids),
                        tokens[0],
                        ans.text,
                    ]
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                completed += len(index)
                print("Generated", name, part, completed, "/", len(wanted), flush=True)
            if matched["renders"][part] not in {h.hexdigest() for h in checks.values()}:
                raise ValueError("Input text or token IDs differ from the original panel")
    if sum(1 for _ in records(folder, name, tmp)) != sum(plan()["size"][name].values()):
        raise ValueError("Incomplete comparison")
    info = dict(
        plan=run.digest(plan()),
        checkpoint=name,
        matched=matched,
        token_ids=ids,
        sha256=run.file_hash(tmp),
    )
    run.write_json(folder / ("choice-" + name + "-info.json"), info)
    os.replace(tmp, folder / ("choice-" + name + ".jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=run.RUNS)
    parser.add_argument("--worker", choices=MEMBERS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    base = args.out.resolve()
    folder = base / NAME
    spec = plan()
    if args.worker and not args.run:
        parser.error("Worker requires --run")
    if not args.worker:
        print(
            len(MEMBERS),
            "configurations,",
            f"{sum(sum(x.values()) for x in spec['size'].values()):,}",
            "one-token choices.",
            run.digest(spec),
            flush=True,
        )
    if not args.run and not args.verify:
        return
    original = base / run.NAME / "manifest.json"
    follow = base / d.NAME / "drafts-plan.json"
    if json.loads(original.read_text()) != run.plan() or json.loads(follow.read_text()) != d.plan():
        parser.error("Different original inputs")
    state = folder / "choices-plan.json"
    if args.run and not state.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            parser.error("Missing plan for existing directory")
        run.write_json(state, spec)
    if not state.exists() or json.loads(state.read_text()) != spec:
        parser.error("Changed plan")
    if args.worker:
        acquire(base, args.worker)
        return
    tokens = {}
    for name in MEMBERS:
        if args.run and not (folder / ("choice-" + name + ".jsonl")).exists():
            print("Starting", name, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.evidence.choices.run",
                    "--run",
                    "--worker",
                    name,
                    "--out",
                    str(base),
                ],
                cwd=ROOT.parents[2],
                check=True,
            )
        info = check(base, name)
        if tokens.setdefault(name[:2], info["token_ids"]) != info["token_ids"]:
            raise ValueError("Letter token IDs differ within group")
        print("Validated", name, flush=True)
    print("All choices validated.", flush=True)


if __name__ == "__main__":
    main()
