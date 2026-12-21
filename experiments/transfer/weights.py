"""Download public, revision-pinned weights and construct a fixed local comparison."""

import hashlib
import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path

from .items import ROOT, digest

PINS = json.loads((ROOT / "pins.json").read_text())
SMOL = ("sm_parent", "sm_math", "sm_code", "sm_if")
MERGE = {
    "sources": {k: PINS[k]["revision"] for k in SMOL},
    "coefficient": 0.6,
    "method": "parent plus scaled sum of teacher deltas, fp32 to bfloat16",
}
MODELS = (*PINS, "sm_merge")
STOPS = {"q4": [151643, 151645], "q8": [151643, 151645], "q9": [248044, 248046], "sm": [128012]}


def identity(name):
    if name == "sm_merge":
        return "local/SmolLM3-task-arithmetic", digest(MERGE)
    return PINS[name]["id"], PINS[name]["revision"]


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(name):
    from huggingface_hub import snapshot_download

    pin = PINS[name]
    for attempt in range(3):
        try:
            path = Path(
                snapshot_download(
                    repo_id=pin["id"],
                    revision=pin["revision"],
                    token=False,
                    max_workers=4,
                    allow_patterns=["*.json", "*.jinja", "*.txt", *pin["weights"]],
                )
            )
            break
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
    if path.name != pin["revision"]:
        raise ValueError(f"Snapshot revision mismatch for {name}")
    return path


def verified(name):
    path = snapshot(name)
    pin = PINS[name]
    for filename, sha in {**pin["weights"], "tokenizer.json": pin["tokenizer"]}.items():
        if file_hash(path / filename) != sha:
            raise ValueError(f"Content mismatch for {name} {filename}")
    return path


def merge_param(base, teachers):
    import torch

    if len(teachers) != 3 or any(t.shape != base.shape or t.dtype != base.dtype for t in teachers):
        raise ValueError("Incompatible teacher tensors")
    if base.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 weights")
    parent = base.float()
    delta = torch.zeros_like(parent)
    for t in teachers:
        delta.add_(t.float() - parent)
    result = (parent + MERGE["coefficient"] * delta).to(torch.bfloat16)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite merged parameter")
    return result.contiguous()


def build_merge(dest):
    """Keep only one merged shard in memory. No teacher or merged weights enter the archive."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    dest.mkdir(parents=True, exist_ok=True)
    paths = {k: verified(k) for k in SMOL}
    for f in paths["sm_math"].iterdir():
        if f.suffix in {".json", ".jinja", ".txt"} and not f.name.endswith(".index.json"):
            shutil.copyfile(f, dest / f.name)
    index = {"metadata": {"total_size": 0}, "weight_map": {}}
    hashes = {}
    with ExitStack() as stack:
        files = {}
        for name, p in paths.items():
            files[name] = {}
            for shard in PINS[name]["weights"]:
                f = stack.enter_context(safe_open(p / shard, framework="pt", device="cpu"))
                for key in sorted(f.keys()):
                    if key in files[name]:
                        raise ValueError("Duplicate parameter")
                    files[name][key] = f
        keys = set(files["sm_parent"])
        if any(set(f) != keys for f in files.values()):
            raise ValueError("Missing or incompatible teacher parameters")
        # Replicate the teacher split to keep the model index simple.
        for shard in PINS["sm_math"]["weights"]:
            with safe_open(paths["sm_math"] / shard, framework="pt", device="cpu") as teacher:
                tensors = {}
                for key in sorted(teacher.keys()):
                    values = [files[k][key].get_tensor(key) for k in SMOL]
                    t = merge_param(values[0], values[1:])
                    tensors[key] = t
                    index["weight_map"][key] = shard
                    index["metadata"]["total_size"] += t.nelement() * t.element_size()
                save_file(tensors, dest / shard, metadata={"format": "pt"})
                hashes[shard] = file_hash(dest / shard)
                del tensors
    if index["metadata"]["total_size"] != 2 * PINS["sm_parent"]["parameters"]:
        raise ValueError("Incorrect merged size")
    (dest / "model.safetensors.index.json").write_text(json.dumps(index, sort_keys=True))
    return dest, hashes
