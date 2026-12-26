"""Check the decomposed grader on held-out development questions and constructed cases."""

import gzip
import json
from collections import Counter

from .. import grader_calibration as g
from ..factorial import design as d
from ..factorial.quality import audit_set, support
from .development import ROOT, read


def rubric():
    with gzip.open(ROOT / "rubric.json.gz", "rt") as raw:
        info = json.load(raw)
    if set(info["data"]) != set(g.CASES):
        raise ValueError("Incomplete development conditions")
    controls = Counter()
    for x, (t, _, _, _, gold) in zip(info["fixtures"], g.fixtures(), strict=True):
        if x["gold"] != gold or x["type"] != t or x["j"] != g.decision(x["parts"])["j"]:
            raise ValueError("Inconsistent constructed check")
        controls[t] += int(x["j"] == gold)

    summary = {}
    for name in g.CASES:
        rows = info["data"][name]
        for x, (u, f, j, _) in zip(rows, g.jobs(name), strict=True):
            if (x["id"], x["form"], x["draw"]) != (u, f, j):
                raise ValueError("Unaligned answers")
            if x["j"] not in (0, 1) or x["m"] not in (0, 1):
                raise ValueError("Missing grade")
            result = g.decision(x["parts"])
            if (result["j"], result["judge_in"]) != (x["j"], x["judge_in"]):
                raise ValueError("Inconsistent judgment")
        s = support(rows)
        summary[name] = dict(
            n=s["count"],
            prompts=s["exact_prompts"],
            **{"n" + k: v for k, v in s["cells"].items()},
            all_cells=s["all_cells"],
            rescue_pairs=s["rescue_opportunities"],
            bonus_pairs=s["bonus_opportunities"],
            caps=s["capped"],
            cap_approved=sum(x["j"] for x in rows if x["stop"] == "length"),
            generated_tokens=s["tokens"],
            judge_input_tokens=s["judge_inputs"],
        )
    ref = {
        z["panel"]: {k: int(v) for k, v in z.items() if k != "panel"}
        for z in read("rubric_summary.csv")
    }
    if ref != summary:
        raise ValueError("Discrepant rubric counts")

    def score(name):
        x = summary[name]
        return (
            min(x["rescue_pairs"], x["bonus_pairs"]),
            x["all_cells"],
            min(x["n" + s] for s in ("00", "01", "10", "11")),
            -x["caps"],
        )

    name = max(g.CASES, key=score)
    rows = info["data"][name]
    samples = read("rubric_audit.csv")
    cat = Counter()
    same = Counter()
    for i, (j, r) in enumerate(zip(audit_set(rows), samples, strict=True)):
        if (
            int(r["audit_number"]) != i + 1
            or r["id"] != rows[j]["id"]
            or any(int(r[k]) != rows[j][k] for k in ("form", "draw", "m", "j"))
            or r["label"] not in ("0", "1")
            or int(r["capped"]) != int(rows[j]["stop"] == "length")
        ):
            raise ValueError("Audit mismatch")
        k = r["m"] + r["j"]
        cat[k] += 1
        same[k] += int(r["j"] == r["label"])
    return dict(
        development_design=info["design"],
        selected=name,
        measures=summary,
        fixtures=dict(controls),
        audit=dict(
            n=sum(cat.values()), agree=sum(same.values()), count=dict(cat), agreements=dict(same)
        ),
    )


def recalibration():
    """An exploratory stricter threshold, selected on development and frozen for a new draw."""
    from ..grader_check import CUTOFF

    with gzip.open(ROOT / "rubric.json.gz", "rt") as raw:
        info = json.load(raw)

    def high(x):
        return int(g.decision(x["parts"])["margin"] > CUTOFF)

    panels = {}
    for name in g.CASES:
        data = info["data"][name]
        rows = [dict(x, j=high(x)) for x in data]
        s = support(rows)
        panels[name] = {k: v for k, v in s.items() if k not in ("counts", "ties")}

    def key(k):
        t = panels[k]
        return (
            min(t["rescue_opportunities"], t["bonus_opportunities"]),
            t["all_cells"],
            min(t["cells"].values()),
            -t["capped"],
        )

    checks = Counter()
    for x in info["fixtures"]:
        checks[x["type"]] += int(high(x) == x["gold"])
    selected = rubric()["selected"]
    prev = info["data"][selected]
    agreement = sum(
        high(prev[i]) == int(y["label"])
        for i, y in zip(audit_set(prev), read("rubric_audit.csv"), strict=True)
    )
    return dict(
        selected=max(g.CASES, key=key),
        criterion=CUTOFF,
        cases=dict(checks),
        original_audit=agreement,
        panels=panels,
    )


if __name__ == "__main__":
    print(d.canonical(rubric()))
    print(d.canonical(recalibration()))
