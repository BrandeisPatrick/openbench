"""One frozen parent. The only trainable tensors are rank-16 attention adapters."""

import math
import os
import random
import shutil
import time

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from . import design as d
from .grades import reward
from .inputs import model_path, prompts, tokenizer, verify


class LowRank(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base = linear
        self.a = nn.Parameter(
            torch.empty(
                d.RANK, linear.in_features, device=linear.weight.device, dtype=torch.float32
            )
        )
        self.b = nn.Parameter(
            torch.zeros(
                linear.out_features, d.RANK, device=linear.weight.device, dtype=torch.float32
            )
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        z = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return y + z * (d.ALPHA / d.RANK)


def install(model, seed):
    torch.manual_seed(seed)
    model.requires_grad_(False)
    model.eval()
    modules = {}
    for i, block in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj"):
            raw = getattr(block.self_attn, name)
            if not isinstance(raw, nn.Linear):
                raise TypeError("Expected unmodified projection")
            layer = LowRank(raw)
            setattr(block.self_attn, name, layer)
            modules[f"model.layers.{i}.self_attn.{name}"] = layer
    if not modules:
        raise ValueError("No adapters")
    return modules


def uninstall(model, modules):
    for i, block in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj"):
            layer = modules[f"model.layers.{i}.self_attn.{name}"]
            setattr(block.self_attn, name, layer.base)


def logps(model, prefix, answers):
    """Sum of answer token log probabilities. Score neither prompt nor right padding."""
    if not prefix or any(not a for a in answers):
        raise ValueError("Empty training sequence")
    seqs = [prefix + a for a in answers]
    v = max(map(len, seqs))
    device = model.get_input_embeddings().weight.device
    tokens = torch.tensor([s + [0] * (v - len(s)) for s in seqs], device=device, dtype=torch.long)
    # Right padding is always after the last measured response token.
    out = model.model(input_ids=tokens[:, :-1], use_cache=False, return_dict=True)
    start = len(prefix) - 1
    states = out.last_hidden_state[:, start:, :]
    valid = (
        torch.arange(states.shape[1], device=device)[None, :]
        < torch.tensor([len(x) for x in answers], device=device)[:, None]
    )
    logits = model.get_output_embeddings()(states[valid]).float()
    nll = F.cross_entropy(logits, tokens[:, start + 1 :][valid], reduction="none")
    return -torch.stack([part.sum() for part in nll.split([len(x) for x in answers])])


def objective(method, lp, ref, scores):
    """Average within prompt first. All strict preferences have equal weight in DPO."""
    r = torch.as_tensor(scores, device=lp.device, dtype=lp.dtype)
    if r.shape != lp.shape or ref.shape != lp.shape or len(r) < 2:
        raise ValueError("Incorrect candidate group")
    if method == "weighted":
        return -(lp * torch.softmax(r * math.log(4), dim=0)).sum()
    if method != "dpo":
        raise ValueError("Unknown procedure")
    gap = (lp - ref.detach()) * d.BETA
    pairs = r[:, None] > r[None, :]
    return (F.softplus(gap[None, :] - gap[:, None]) * pairs).sum() / pairs.sum().clamp(min=1)


def group_data(rows, input_ids):
    out = []
    for offset in range(0, len(rows), d.TRAIN_DRAWS):
        block = rows[offset : offset + d.TRAIN_DRAWS]
        q = block[0]["id"]
        if len(block) != d.TRAIN_DRAWS or any(x["id"] != q or x["form"] != 0 for x in block):
            raise ValueError("Bad training grouping")
        prefix = input_ids[(q, 0)]
        replies = []
        for x in block:
            if len(prefix) != x["in"]:
                raise ValueError("Training tokenizer mismatch")
            ids = list(x["ids"])
            if x["stop"] == "stop" and (not ids or ids[-1] not in d.STOPS):
                raise ValueError("Cannot infer an unrecorded termination token")
            if not ids or len(ids) > d.CAP:
                raise ValueError("Invalid continuation")
            replies.append(ids)
        scores = {rule: [reward(rule, x["m"], x["j"]) for x in block] for rule in d.RULES}
        out.append((prefix, replies, scores))
    return out


def reference(model, groups):
    with torch.no_grad():
        return [logps(model, ids, replies).detach() for ids, replies, _ in groups]


def fit(model, groups, refs, seed, method, rule, report=None):
    if len(groups) != len(refs) or not groups:
        raise ValueError("Unaligned data")
    modules = install(model, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=d.LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    indices = list(range(len(groups)))
    random.Random(seed).shuffle(indices)
    history = []
    start = time.monotonic()
    try:
        for lo in range(0, len(indices), d.PROMPTS_PER_STEP):
            batch = indices[lo : lo + d.PROMPTS_PER_STEP]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for i in batch:
                prefix, replies, scores = groups[i]
                lp = logps(model, prefix, replies)
                loss = objective(method, lp, refs[i], scores[rule]) / len(batch)
                loss.backward()
                total = total + loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            opt.step()
            history.append([float(total), float(norm)])
            if report is not None and len(history) % 16 == 0:
                report(len(history))
            if not math.isfinite(history[-1][0]):
                raise ValueError("Nonfinite loss")
        with torch.no_grad():
            witness = []
            for i in range(0, len(groups), max(1, len(groups) // 32)):
                prefix, replies, marks = groups[i]
                r = marks[rule]
                dif = (logps(model, prefix, replies) - refs[i]).cpu().tolist()
                witness.extend(
                    dif[u] - dif[v] for u, ru in enumerate(r) for v, rv in enumerate(r) if ru > rv
                )
        delta = {
            f"base_model.model.{key}.lora_{side}.weight": getattr(layer, side.lower())
            .detach()
            .cpu()
            .clone()
            for key, layer in modules.items()
            for side in ("A", "B")
        }
        if not any(torch.count_nonzero(v) for k, v in delta.items() if "lora_B." in k):
            raise ValueError("Training completed without any parameter updates")
        if any(not torch.isfinite(v).all() for v in delta.values()):
            raise ValueError("Nonfinite weights")
    finally:
        uninstall(model, modules)
    return delta, dict(
        steps=len(history),
        order=d.digest(indices),
        loss_norm=history,
        seconds=time.monotonic() - start,
        strict_margin_mean=sum(witness) / len(witness) if witness else None,
        witness_pairs=len(witness),
        parameters=sum(p.numel() for p in params),
    )


def export_adapter(path, tensors):
    path.mkdir(exist_ok=True, parents=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    config = dict(
        r=d.RANK,
        lora_alpha=d.ALPHA,
        lora_dropout=0.0,
        bias="none",
        base_model_name_or_path=d.PINS["qwen"]["id"],
        inference_mode=True,
        peft_type="LORA",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    d.save(path / "adapter_config.json", config)


def train(root):
    from transformers import AutoModelForCausalLM

    from .mask import assignments

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Full training requires the remote GPU")
    base = model_path("qwen")
    tok = tokenizer(base)
    records = verify(root, "train", d.schedule("train"), True)
    groups = group_data(records, prompts(tok))
    if len(groups) != 512:
        raise ValueError("Incomplete candidate bank")
    model = AutoModelForCausalLM.from_pretrained(
        str(base),
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval().requires_grad_(False)
    print("Reference log probabilities", flush=True)
    refs = reference(model, groups)
    if not all(torch.isfinite(x).all().item() for x in refs):
        raise ValueError("Bad reference")
    source = d.file_hash(root / "grades/train.jsonl")
    level = {r: sum(len(set(g[2][r])) > 1 for g in groups) for r in d.RULES}
    if not min(level.values()):
        raise ValueError("No training preferences in at least one rule")
    d.save(
        root / "training_support.json",
        dict(
            shared_bank=source,
            groups=len(groups),
            active=level,
            reference=d.digest([r.cpu().tolist() for r in refs]),
        ),
    )
    for i, arm in enumerate(assignments(root)):
        dest = root / "adapters" / arm["id"]
        log = root / "fits" / (arm["id"] + ".json")
        if log.exists():
            old = d.read(log)
            if (
                any(d.file_hash(dest / f) != s for f, s in old["weights"].items())
                or old["source"] != source
            ):
                raise ValueError("Previous training output differs")
            continue
        if dest.exists():
            raise ValueError("Unverified adapter directory")
        print("Starting fit", i + 1, flush=True)
        tensors, stats = fit(
            model,
            groups,
            refs,
            arm["seed"],
            arm["method"],
            arm["rule"],
            lambda n, i=i: print("Fit", i + 1, "step", n, flush=True),
        )
        folder = dest.with_name(arm["id"] + ".pending")
        if folder.exists():
            shutil.rmtree(folder)
        export_adapter(folder, tensors)
        os.replace(folder, dest)
        meta = dict(
            id=arm["id"],
            source=source,
            plan=d.digest(d.read(root / "plan.json")),
            weights={f.name: d.file_hash(f) for f in dest.iterdir()},
            **stats,
        )
        d.save(log, meta)
        print("Completed fit", i + 1, "seconds", round(stats["seconds"], 1), flush=True)
