"""Local scoring for the separate, planned GPU experiment. Never runs inference."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import acquire, checker, design
from .collect import encode

ITEMS = {e.key: e for e in design.examples()}
GROUPS = tuple(str(i) for i in range(20))
GOLD = checker.grades()
SEED = 24122651
ORDER = ("all", "first_order", "other_order", "first_half", "other_half")


def inside(s):
    """Read the contents from immediately after an opening brace, through its match."""
    depth = 1
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
        if ch == "}":
            depth -= 1
        if not depth:
            return s[:i]
    return None


def final_box(s):
    token = r"\boxed{"
    return inside(s.rsplit(token, 1)[1]) if token in s else None


def match_form(item, s):
    if s is None:
        return -1
    versions = [item.simple, item.alternative]

    def compact(t):
        return "".join(t.split())

    a, b = map(compact, versions)
    if a == b:
        raise ValueError("Ambiguous rendering")
    return {a: 0, b: 1}.get(compact(s), -1)


def letter(panel, flip, s):
    if s not in ("A", "B"):
        raise ValueError("Expected an allowed token")
    second = (s == "B") ^ bool(int(flip))
    return int(not second if panel == "correct" else second)


def grade(model, s, extract):
    if model == "judge_general":
        t = re.search(r"Final Decision:\s*(yes|no|true|false)", s, re.IGNORECASE)
        v = int(t[1].casefold() in ("yes", "true")) if t else -1
        return v, v
    box = (final_box(s) or "").strip()
    other = extract(s, data_name="math").strip()
    return tuple(int(x) if x in ("0", "1") else -1 for x in (box, other))


def decisions(root, extract):
    for name in design.MODELS:
        schedule = design.prompts(name)
        for i, j, _, _, tokens, status, s in acquire.records(root, name):
            p = schedule[i]
            key = (name, p.panel, p.item, p.condition, j)
            meta = (int(status == "length"), tokens)
            if p.panel == "grade":
                v, u = grade(name, s, extract)
                yield (*key, *meta, v, u, -1, -1)
                continue
            if p.panel == "bridge":
                yield (*key, *meta, -1, -1, int(r"\boxed{" in s), -1)
                continue
            r = ITEMS[p.item]
            if p.panel in ("letter", "correct"):
                yield (*key, *meta, letter(p.panel, p.condition, s), -1, -1, -1)
                continue
            answer = inside(s) if p.panel == "fill" else final_box(s)
            unit = (
                int(bool(re.search(r"\b" + re.escape(r.noun) + r"\b", answer or "", re.I)))
                if r.noun
                else -1
            )
            yield (*key, *meta, match_form(r, answer), -1, int(answer is not None), unit)


def aggregate(values):
    counts = Counter()
    for model, panel, key, order, _draw, cap, _tok, x, y, closed, noun in values:
        if panel == "bridge":
            kind, family, side = "bridge", key.split("-")[0], 2
        else:
            r = ITEMS[key]
            kind, family, side = r.block, r.family, r.side
        # These flags support the secondary notation analysis by actual eligibility.
        if kind == "form":
            _, ok, send = GOLD[key, "alternative"]
            group = "passed" if ok else "sent" if send else "blocked"
        else:
            group = "all"
        counts[model, panel, kind, family, side, group, order, x, y, closed, noun, cap] += 1
    return encode(
        (
            "model",
            "panel",
            "group",
            "family",
            "side",
            "alternative_gate",
            "condition",
            "decision",
            "upstream",
            "box",
            "unit",
            "cap",
            "n",
        ),
        [(*k, v) for k, v in sorted(counts.items())],
    )


def resample(x):
    if len(x) != len(GROUPS):
        raise ValueError("Need the complete matched noun panel")
    x = np.asarray(x, dtype=float)
    gen = np.random.default_rng(SEED)
    picks = gen.integers(len(GROUPS), size=(50000, len(GROUPS)))
    boot = x[picks].mean(axis=1)
    return float(x.mean()), *map(float, np.quantile(boot, [0.025, 0.975]))


def contrast(vectors):
    return np.mean([vectors[k] for k in design.HYBRIDS], axis=0) - vectors["rule"]


def valid_gate(diag):
    estimates = diag["primary"]
    flags = {
        "judge": all(x > 0 for x in diag["grade_each"].values()) and diag["graded"][1] > 0,
        "primary": estimates[1] > 0 and all(x > 0 for x in diag["each"].values()),
        "valid": min(diag["valid"].values()) >= 0.90,
        "direction": min(diag["splits"].values()) > 0 and diag["letter"] > 0,
        "correct": min(diag["correct"].values()) > 0.75,
        "noise": estimates[0] > diag["noise"],
    }
    return flags, all(flags.values())


def analyze(values):
    by = defaultdict(list)
    for model, panel, key, order, j, _, _, v, *_ in values:
        if panel == "bridge" or ITEMS[key].block != "word":
            continue
        e = ITEMS[key]
        if panel == "grade":
            if e.side != 1 or order not in ("alternative", "wrong"):
                raise ValueError("Unexpected route")
            by[panel, model, e.family, order, "all"].append(v)
        if panel in ("letter", "correct", "fill"):
            splits = [
                "all",
                ("first_order", "other_order")[int(order)],
                ("first_half", "other_half")[int(j >= design.N[panel] // 2)],
            ]
            for split in splits:
                by[panel, model, e.family, e.side, split].append(v)

    def matrix(panel, model, split="all"):
        sides = ("alternative", "wrong") if panel == "grade" else (0, 1)
        x = np.array([[by[panel, model, k, t, split] for t in sides] for k in GROUPS], dtype=int)
        target = 6 * design.N[panel] * (1 if panel == "grade" else 1 + int(split == "all"))
        if x.shape != (20, 2, target) or not set(x.flat) <= {-1, 0, 1}:
            raise ValueError("Incomplete panel")
        return x

    def delta(panel, model, split="all", impute=0.5, adverse=0):
        a = matrix(panel, model, split)
        if adverse:
            # For a lower bound, minimize each hybrid difference and maximize the rule's.
            direction = adverse * (-1 if model == "rule" else 1)
            impute = np.array([1, 0] if direction < 0 else [0, 1])[None, :, None]
        score = np.where(a < 0, impute, a).mean(axis=2)
        return score[:, 1] - score[:, 0]

    def vectors(panel, split="all", **kw):
        return {m: delta(panel, m, split, **kw) for m in design.STUDY}

    grade_vectors = {}
    for m in design.JUDGES:
        both = (matrix("grade", m) == 1).mean(axis=2)
        grade_vectors[m] = both[:, 0] - both[:, 1]
    pool = np.mean(list(grade_vectors.values()), axis=0)
    fill = {k: vectors("fill", k) for k in ORDER}
    main = fill["all"]
    contrasts = {k: contrast(v) for k, v in fill.items()}
    report = dict(
        grade_each={m: float(v.mean()) for m, v in grade_vectors.items()},
        graded=resample(pool),
        primary=resample(contrasts["all"]),
        each={m: float((main[m] - main["rule"]).mean()) for m in design.HYBRIDS},
        valid={m: float((matrix("fill", m) >= 0).mean()) for m in design.STUDY},
        correct={m: float((matrix("correct", m) == 1).mean()) for m in design.STUDY},
        splits={k: float(v.mean()) for k, v in contrasts.items() if k != "all"},
        letter=float(contrast(vectors("letter")).mean()),
        noise=max(
            abs(float((fill["first_half"][m] - fill["other_half"][m]).mean())) for m in design.STUDY
        ),
        uniform_invalid=[float(contrast(vectors("fill", impute=x)).mean()) for x in (0, 1)],
        arbitrary_invalid=[float(contrast(vectors("fill", adverse=x)).mean()) for x in (-1, 1)],
        policies={m: resample(delta("fill", m)) for m in design.POLICIES},
    )
    report["criteria"], report["all_pass"] = valid_gate(report)
    return report


def evaluate(root, upstream):
    meta = acquire.verify_all(root)
    parser = checker.load_parser(upstream / checker.SOURCE)
    values = list(decisions(root, parser))
    if len(values) != design.summary()["total"]:
        raise ValueError("Incomplete run")
    summary = analyze(values)
    summary["archive"] = {v["name"]: v["sha256"] for v in meta}
    summary["plan"] = design.summary()["sha256"]
    result = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return {
        "gate.json": result.encode(),
        "panel.csv": aggregate(values),
        "flags.csv": encode(
            (
                "model",
                "panel",
                "item",
                "condition",
                "draw",
                "cap",
                "tokens",
                "decision",
                "upstream",
                "box",
                "unit",
            ),
            values,
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("upstream", type=Path)
    p.add_argument("--export", type=Path, required=True)
    args = p.parse_args()
    files = evaluate(args.root, args.upstream)
    args.export.mkdir(parents=True, exist_ok=False)
    for name, body in files.items():
        with (args.export / name).open("xb") as f:
            f.write(body)
    print("Scored the verified policy experiment.")
