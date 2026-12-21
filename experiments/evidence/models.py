"""Checked public weights. The only constructed control is the earlier SmolLM3 merge."""

import json
from functools import cache
from pathlib import Path

from experiments.transfer import weights as previous

from .cases import ROOT

EXTRA = json.loads((ROOT / "pins.json").read_text())
PINS = {**previous.PINS, **EXTRA}
TEACHERS = {
    "q4": ("q4_math", "q4_science", "q4_code", "q4_if", "q4_agent"),
    "q8": ("q8_math", "q8_science", "q8_code", "q8_if", "q8_agent"),
    "q9": ("q9_stem", "q9_percept", "q9_video"),
    "sm": ("sm_math", "sm_code", "sm_if"),
}
CANDIDATES = {
    "q4": ("q4_mopd", "q4_mix", "q4_parent", "q4_merge"),
    "q8": ("q8_mopd", "q8_mix", "q8_parent", "q8_merge"),
    "q9": ("q9_mopd", "q9_mix", "q9_parent"),
    "sm": ("sm_mopd", "sm_parent", "sm_merge"),
}
STAGES = ("tu", "ol")
ROSTER = (
    "q4_mix",
    "q4_mopd",
    "tu_sft",
    "tu_dpo",
    "tu_rlvr",
    "ol_sft",
    "ol_dpo",
    "ol_rlvr",
    "q8_mix",
    "q8_mopd",
    "q9_mix",
    "q9_mopd",
    "q4_parent",
    "q4_merge",
    "q8_parent",
    "q8_merge",
    "q9_parent",
    "sm_parent",
    "sm_mopd",
    *TEACHERS["sm"],
    "sm_merge",
    *TEACHERS["q4"],
    *TEACHERS["q8"],
    *TEACHERS["q9"],
)
STOPS = {**previous.STOPS, "tu": [128001], "ol": [100257, 100265]}
DISCOVERY = ("q4_mix", "q4_mopd")


def identity(name):
    if name == "sm_merge":
        return previous.identity(name)
    return PINS[name]["id"], PINS[name]["revision"]


def parts(name):
    return (("learn",) if name in DISCOVERY else ()) + ("test", "work")


def seed(name, part, index):
    return (
        30_000_000
        + ROSTER.index(name) * 200_000
        + ("learn", "test", "work").index(part) * 50_000
        + index
    )


@cache
def snapshot(name):
    import time

    from huggingface_hub import snapshot_download

    pin = PINS[name]
    for trial in range(3):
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
            if trial == 2:
                raise
            time.sleep(2**trial)
    if path.name != pin["revision"]:
        raise ValueError(f"Wrong revision for {name}")
    return path


def verified(name):
    path = snapshot(name)
    pin = PINS[name]
    for file, sha in {**pin["weights"], "tokenizer.json": pin["tokenizer"]}.items():
        if previous.file_hash(path / file) != sha:
            raise ValueError(f"Hash mismatch for {name}, {file}")
    return path
