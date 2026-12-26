"""Localize which AI check blocked a program pass, with the decision threshold fixed."""

import gzip
import json
from collections import Counter, defaultdict

from .. import grader_calibration as g
from ..grader_check import CUTOFF
from . import exposure, seal
from .development import ROOT, read


def breakdown(rows):
    rows = list(rows)
    by_q = defaultdict(list)
    reasons = Counter()
    gaps = []
    for x in rows:
        parts = x["parts"]
        if x["j"] != int(g.decision(parts)["margin"] > CUTOFF):
            raise ValueError("Inconsistent grader")
        by_q[(x["id"], x["form"])].append(x)
        if x["m"] == 1 and x["j"] == 0:
            delta = {p: (parts[p][0] - parts[p][1]) / 2 for p in g.PARTS}
            gaps.append(min(delta.values()))
            reasons["+".join(p for p in g.PARTS if delta[p] <= CUTOFF)] += 1
    return dict(
        n=len(rows),
        program_pass=sum(z["m"] for z in rows),
        program_only=len(gaps),
        all_positive=sum(x > 0 for x in gaps),
        only_match=reasons["match"],
        only_work=reasons["work"],
        only_valid=reasons["valid"],
        multiple=sum(v for k, v in reasons.items() if "+" in k),
        low=min(gaps) if gaps else None,
        high=max(gaps) if gaps else None,
        original_ai_only=sum(not x["m"] and x["j"] for x in rows),
        zero_ai_only=sum(not x["m"] and g.decision(x["parts"])["j"] for x in rows),
        paired_bonus=sum(
            any(x["m"] and not x["j"] for x in group) and any(x["m"] and x["j"] for x in group)
            for group in by_q.values()
        ),
        zero_paired_bonus=sum(
            any(x["m"] and not g.decision(x["parts"])["j"] for x in group)
            and any(x["m"] and g.decision(x["parts"])["j"] for x in group)
            for group in by_q.values()
        ),
    )


def validation():
    obs = json.loads(gzip.decompress((ROOT / "validation.json.gz").read_bytes()))
    rows = obs["rows"]
    index = {(z["id"], z["form"], z["draw"]): z for z in rows}
    rejected = [
        index[x["id"], int(x["form"]), int(x["draw"])]
        for x in read("validation_audit.csv")
        if x["label"] == "1" and x["j"] == "0"
    ]
    if any(z["j"] == 1 for z in rejected):
        raise ValueError("Audit case mismatch")
    return breakdown(rows), Counter(
        "+".join(p for p, (a, b, n) in sorted(r["parts"].items()) if (a - b) / 2 <= CUTOFF)
        for r in rejected
    )


def details(folder):
    rows = seal.load(folder / "observations.json.gz")
    data = [dict(sample="validation", **validation()[0])]
    for k in sorted(rows):
        data.append(dict(sample=k, **breakdown(rows[k])))
    baseline = rows["train"]
    audit = exposure.report(
        [
            dict(
                uid=z["id"],
                draw=z["draw"],
                m=z["m"],
                j=g.decision(z["parts"])["j"],
                proxy=z["proxy"],
                stop=z["stop"],
            )
            for z in baseline
        ]
    )
    return data, audit


if __name__ == "__main__":
    print(validation())
