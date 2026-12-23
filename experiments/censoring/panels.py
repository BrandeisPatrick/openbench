"""Read only the previously released numerical indicators, including failures."""

import csv
import hashlib
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PLAN = "024fa8f1ae70048bb584fee2edf30881f87e2648"
PANEL = {
    "discovery": "delivery/results/discovery_items.csv",
    "transfer": "delivery/results/heldout_items.csv",
    "matched": "confirm/results/replies.csv",
}
CHECKS = {
    "protocol": "7fe0acec76a822a452e6edc578fad03749ab5c76134d96cc79a071e5b117ae8f",
    "discovery": "8c8ffa9f3bb07ec1697f3c991a3be16fc65bd1b19953b8653ffcedce010c0bfa",
    "transfer": "4d560496870b968df57131cee86e23a594e98c8cb478e4ec8a691c271fd622fa",
    "matched": "851c9a506e3dcbc995b84357379c69ec217cb17c02fa742d1e222db6af0ec093",
}
ALL = ("45", "46", "47", "48", "5", "55")
RECENT = ALL[2:]
EXTRA = ("48d", "5d")


def category(row):
    bits = [int(row[k]) for k in ("def128", "def256", "def512", "contains_def")]
    start = int(row["starts_fence"])
    refusal = int(row["refused"])
    if bits != sorted(bits) or set([*bits, start, refusal]) - {0, 1}:
        raise ValueError("Invalid indicator")
    if not bits[-1] or refusal:
        return -1
    return bits.index(1) * 2 + start


def read():
    if hashlib.sha256((ROOT / "protocol.md").read_bytes()).hexdigest() != CHECKS["protocol"]:
        raise ValueError("Changed analysis design")
    panels = defaultdict(dict)
    for key, filename in PANEL.items():
        file = ROOT.parent / filename
        if hashlib.sha256(file.read_bytes()).hexdigest() != CHECKS[key]:
            raise ValueError("Changed indicator file")
        with file.open(newline="") as f:
            for r in csv.DictReader(f):
                if key == "matched" and r["task"] != "1":
                    continue
                panel = "opposite" if key == "matched" and int(r["flip"]) else key
                arm = (panel, r["model"], int(r.get("limit", 512)), r.get("request", "standard"))
                pos = tuple(int(r[k]) for k in ("case", "spec", "draw"))
                if pos in panels[arm]:
                    raise ValueError("Repeated row")
                panels[arm][pos] = category(r)
    if len(panels) != 32 or sum(map(len, panels.values())) != 7104:
        raise ValueError("Unexpected cells")
    return panels


def comparisons(data):
    def group(name, m, cap=512, order="standard", draw=None, ids=None):
        chosen = data[name, m, cap, order]
        n = 48 if name == "transfer" else 96
        keys = tuple(sorted(ids)) if ids is not None else tuple(range(n))
        sub = (draw,) if draw is not None else ((0,) if name == "transfer" else (0, 1))
        values = [[chosen[k, s, r] for s, r in product((0, 1), sub)] for k in keys]
        if ids is None and draw is None and len(keys) * len(sub) * 2 != len(chosen):
            raise ValueError("Wrong problem count")
        return np.array(values)

    def emit(
        panel, kind, a, b, ca=512, cb=512, oa="standard", ob="standard", subset=None, split=False
    ):
        left = group(panel, a, ca, oa, 0 if split else None, subset)
        right = group(panel, b, cb, ob, 1 if split else None, subset)
        if left.shape != right.shape:
            raise ValueError("Unmatched samples")
        meta = dict(
            panel=panel, contrast=kind, a=a, b=b, cap_a=ca, cap_b=cb, order_a=oa, order_b=ob
        )
        return meta, left, right

    for name in ("discovery", "matched", "opposite"):
        models = ALL if name == "discovery" else RECENT
        for a, b in pairwise(models):
            yield emit(name, "release", a, b)
        for m in models:
            yield emit(name, "draw", m, m, split=True)
    cases = [{i for i, _, _ in data["discovery", m, 512, "standard"]} for m in EXTRA]
    if cases[0] != cases[1] or len(cases[0]) != 24:
        raise ValueError("Inconsistent disabled controls")
    for a, b, kind in (
        ("48", "48d", "thinking"),
        ("5", "5d", "thinking"),
        ("48d", "5d", "subset"),
        ("48", "5", "subset"),
    ):
        yield emit("discovery", kind, a, b, subset=cases[0])
    for cap, arm in product((512, 1536), ("standard", "first")):
        for a, b in pairwise(RECENT):
            yield emit("transfer", "release", a, b, cap, cap, arm, arm)
    for m in RECENT:
        for cap in (512, 1536):
            yield emit("transfer", "prompt", m, m, cap, cap, "standard", "first")
        for arm in ("standard", "first"):
            yield emit("transfer", "budget", m, m, 512, 1536, arm, arm)
