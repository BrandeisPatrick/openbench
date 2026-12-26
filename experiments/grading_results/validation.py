"""Verification of the final pre-fit development check."""

import gzip
import json
from collections import Counter

from .. import grader_check as c
from ..factorial import design as d
from ..factorial.quality import audit_set
from .development import ROOT, read
from .rubric import recalibration


def validation():
    with gzip.open(ROOT / "validation.json.gz", "rt") as stream:
        obs = json.load(stream)
    if recalibration()["selected"] != c.INSTRUCTION:
        raise ValueError("Changed instruction")
    rows = obs["rows"]
    for z, (i, f, j, _) in zip(rows, c.jobs(), strict=True):
        if (z["id"], z["form"], z["draw"]) != (i, f, j) or z["m"] not in (0, 1):
            raise ValueError("Missing validation data")
    grades = c.readout(rows, obs["fixtures"])
    audits = read("validation_audit.csv")
    count = Counter()
    agreement = Counter()
    for position, (z, i) in enumerate(zip(audits, audit_set(rows), strict=True), start=1):
        x = rows[i]
        if (
            z["id"] != x["id"]
            or int(z["audit_number"]) != position
            or z["label"] not in ("0", "1")
            or any(int(z[k]) != x[k] for k in ("form", "draw", "m", "j"))
            or int(z["capped"]) != int(x["stop"] == "length")
        ):
            raise ValueError("Unaligned audit")
        cell = z["m"] + z["j"]
        count[cell] += 1
        agreement[cell] += int(z["label"] == z["j"])
    return dict(
        design=obs["design"],
        cutoff=c.CUTOFF,
        variant=c.INSTRUCTION,
        checks=grades["fixture"],
        support={k: v for k, v in grades["support"].items() if k != "counts"},
        audit=dict(
            n=sum(count.values()),
            agree=sum(agreement.values()),
            counts=dict(count),
            agreements=dict(agreement),
        ),
        capped_approved=sum(x["j"] for x in rows if x["stop"] == "length"),
    )


if __name__ == "__main__":
    print(d.canonical(validation()))
