"""Reconstruct both calibration checks from numeric observations, without GPUs."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from ..factorial import design as d
from ..factorial.quality import audit_set, support

ROOT = Path(__file__).resolve().parent
VARIANTS = ("initial", "brief", "format", "option")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def development():
    data = defaultdict(list)
    for r in read("development_items.csv"):
        panel = r["panel"]
        if panel not in VARIANTS:
            raise ValueError(panel)
        z = dict(
            id=r["uid"],
            stop=r["stop"],
            n=int(r["generated"]),
            c=r["numeric"],
            **{k: int(r[k]) for k in ("form", "draw", "m", "j", "judge_in")},
        )
        if z["m"] not in (0, 1) or z["j"] not in (0, 1) or z["stop"] not in ("length", "stop"):
            raise ValueError("Unresolved development row")
        if panel != "initial" and int(float(r["forward"]) > float(r["reverse"])) != z["j"]:
            raise ValueError("Inconsistent order-corrected judgment")
        data[panel].append(z)
    expected = [job[:3] for job in d.schedule("dev")]
    results = {}
    for p in VARIANTS:
        rows = data[p]
        if [(x["id"], x["form"], x["draw"]) for x in rows] != expected:
            raise ValueError("Unexpected or missing development case")
        s = support(rows)
        results[p] = dict(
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

    def ordering(k):
        r = results[k]
        return (
            min(r["rescue_pairs"], r["bonus_pairs"]),
            r["all_cells"],
            min(r[h] for h in ("n00", "n01", "n10", "n11")),
            -r["caps"],
        )

    best = max(VARIANTS[1:], key=ordering)
    ref = {
        z["panel"]: {k: int(v) for k, v in z.items() if k != "panel"}
        for z in read("development.csv")
    }
    if ref != results:
        raise ValueError("Calibration totals disagree")
    audits = read("audit.csv")
    if len(audits) != 192:
        raise ValueError("Bad number of audit decisions")
    checks = {}
    for p in ("initial", best):
        selected = audit_set(data[p])
        a = [row for row in audits if row["panel"] == p]
        marks = Counter()
        for pos, (i, row) in enumerate(zip(selected, a, strict=True)):
            z = data[p][i]
            if (
                int(row["audit_number"]) != pos + 1
                or z["id"] != row["id"]
                or any(int(row[f]) != z[f] for f in ("form", "draw", "m", "j"))
                or int(row["capped"]) != int(z["stop"] == "length")
                or row["label"] not in ("0", "1")
            ):
                raise ValueError("Audit not aligned")
            marks["agree" if row["label"] == row["j"] else "disagree"] += 1
            marks["approved"] += int(row["j"])
            marks["approved_disputed"] += int(row["j"] == "1" and row["label"] == "0")
        checks[p] = dict(marks)
    fixture = read("fixtures.csv")
    if len(fixture) != 96 or set(Counter(x["type"] for x in fixture).values()) != {16}:
        raise ValueError("Invalid fixture count")
    correct = Counter()
    for z in fixture:
        if int(float(z["forward"]) > float(z["reverse"])) != int(z["j"]):
            raise ValueError("Incorrect paired-label decision")
        correct[z["type"]] += int(z["gold"] == z["j"])
    return dict(measurements=results, chosen=best, audits=checks, fixtures=dict(correct))


if __name__ == "__main__":
    print(d.canonical(development()))
