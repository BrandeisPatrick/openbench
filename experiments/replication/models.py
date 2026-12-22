"""Load public weights or combine the three published specialists at the same size."""

import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

from . import design as d
from .design import core


def download(name):
    from huggingface_hub import snapshot_download

    pin = d.PINS[name]
    for n in range(4):
        try:
            folder = Path(
                snapshot_download(
                    repo_id=pin["id"],
                    revision=pin["revision"],
                    token=False,
                    allow_patterns=[*pin["weights"], *pin["files"]],
                    max_workers=4,
                )
            )
            if folder.name != pin["revision"]:
                raise ValueError("Changed revision")
            return folder
        except (OSError, RuntimeError):
            if n == 3:
                raise
            time.sleep(2**n)


def verified(name):
    path = download(name)
    pin = d.PINS[name]
    for f, h in (pin["files"] | pin["weights"]).items():
        if core.file_hash(path / f) != h:
            raise ValueError("Changed asset " + name + "/" + f)
    return path


def merge_tensor(base, teachers, kind):
    import torch

    if kind not in d.WEIGHTS or len(teachers) != 3:
        raise ValueError("Wrong teacher set")
    if base.dtype not in (torch.bfloat16, torch.float32) or any(
        t.dtype != torch.bfloat16 or t.shape != base.shape for t in teachers
    ):
        raise ValueError("Incompatible parameter")
    out = torch.empty(base.shape, device="cpu", dtype=torch.bfloat16)
    src = [t.flatten() for t in teachers]
    parent = base.flatten()
    size = 4194304
    for start in range(0, out.numel(), size):
        sl = slice(start, start + size)
        z = torch.zeros_like(parent[sl], dtype=torch.float32)
        if kind == "sum":
            p = parent[sl].float()
            for t in src:
                z.add_(t[sl].float() - p)
            z.add_(p)
        else:
            for t in src:
                z.add_(t[sl].float())
            z.div_(3)
        out.flatten()[sl].copy_(z)
        if not torch.isfinite(out.flatten()[sl]).all():
            raise ValueError("Nonfinite merge output")
    return out


def paths_for_merge(name):
    size, kind = name.split("_")
    if kind not in d.WEIGHTS:
        raise ValueError("Unknown merge")
    return {k: verified(size + "_" + k) for k in ("base", *d.TEACHERS)}


def assemble(dest, paths, kind, pin):
    """Use the teachers' tensor set and the published math shard layout."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    dest.mkdir(parents=True, exist_ok=False)
    for f in pin["files"]:
        if f != "model.safetensors.index.json":
            shutil.copyfile(paths["math"] / f, dest / f)
    with ExitStack() as stack:
        maps = {}
        splits = {}
        for key, path in paths.items():
            index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
            tensors = {}
            for shard in sorted(set(index.values())):
                if Path(shard).name != shard:
                    raise ValueError("Unexpected weight filename")
                contents = stack.enter_context(
                    safe_open(path / shard, framework="pt", device="cpu")
                )
                for t in sorted(contents.keys()):
                    if t in tensors or index[t] != shard:
                        raise ValueError("Wrong tensor index")
                    tensors[t] = contents
                    if key == "math":
                        splits.setdefault(shard, []).append(t)
            if set(tensors) != set(index):
                raise ValueError("Incomplete weights")
            maps[key] = tensors
        keys = set(maps["math"])
        if any(set(maps[k]) != keys for k in d.TEACHERS):
            raise ValueError("Different teacher layers")
        extra = set(maps["base"]) - keys
        if (
            not keys <= set(maps["base"])
            or len(extra) != 15
            or not all(t.startswith("mtp.") for t in extra)
        ):
            raise ValueError("Unexpected parent layers")
        if set(splits) != set(pin["weights"]):
            raise ValueError("Wrong shard layout")
        index = {"metadata": {"total_size": 0}, "weight_map": {}}
        hashes = {}
        for shard, names in splits.items():
            merged = {}
            for t in sorted(names):
                teacher = [maps[k][t].get_tensor(t) for k in d.TEACHERS]
                result = merge_tensor(maps["base"][t].get_tensor(t), teacher, kind)
                merged[t] = result
                index["weight_map"][t] = shard
                index["metadata"]["total_size"] += result.numel() * result.element_size()
            save_file(merged, dest / shard, metadata={"format": "pt"})
            hashes[shard] = core.file_hash(dest / shard)
            del merged
        if index["metadata"]["total_size"] != pin["parameters"] * 2:
            raise ValueError("Unexpected number of teacher parameters")
    (dest / "model.safetensors.index.json").write_text(json.dumps(index, sort_keys=True))
    return dest, hashes


def prepare(name, tmp):
    role = name.split("_")[1]
    pin = d.source(name)
    if role not in d.WEIGHTS:
        return verified(name), pin["weights"]
    return assemble(tmp / name, paths_for_merge(name), role, pin)
