"""Run one authorized stage. Preview, validation and analysis are offline by default."""

import argparse
import json
import os
from pathlib import Path

from experiments.delivery import design as old
from experiments.shift import batch, release
from experiments.shift import design as original

from . import design as d

PINS = (
    "4e04b556fffa2e178549f94258b77ad8c3b29dfc750b43d2a9ff34dc6656084f",
    "b4c3b2b3c8b64186331d8f1a64e225a74e5cab24cd9c0c46343e73e164c0ce68",
    "83e919bc9d510ed2ac08dd3c6cd8b8611b53c268c2dc7cb5b894bf5e625ae338",
    "7876ad3705d3fe33d31822a4400b204c715aaf7d0af24ca3e7081ab87aed04ac",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def validate():
    plans = d.manifest()["batches"]
    if tuple(p["sha256"] for p in plans) != PINS or sum(p["n"] for p in plans) != 6144:
        raise ValueError("Frozen order changed")
    previous = (
        read(original.OUT / "opus_decision.json")["cost_usd"]
        + read(old.OUT / "heldout_status.json")["subset_cost_usd"]
    )
    if d.LIMIT > 27.2 or previous + d.LIMIT > 55 or d.INPUT != 400 or d.CAP != 512:
        raise ValueError("Ceiling changed")
    return {
        "n": 6144,
        "prior_usd": previous,
        "new_limit_usd": d.LIMIT,
        "batches": plans,
    }


def stats(part, answers):
    if set(answers) != {d.key(cell) for cell in d.cells(part)}:
        raise ValueError("Mismatched reply set")
    spent = 0
    for row in d.cells(part):
        v = row[0]
        r = answers[d.key(row)]
        if (
            r["state"] != "succeeded"
            or r["model"] != original.IDS[v]
            or r["stop"] not in ("max_tokens", "end_turn", "refusal")
        ):
            raise ValueError("Unsuccessful or mismatched completion. Do not repeat the batch.")
        if (
            not isinstance(r["text"], str)
            or not 0 < r["input"] <= d.INPUT
            or not 0 <= r["output"] <= d.CAP
        ):
            raise ValueError("Unexpected input or output")
        spent += original.half_micros(v, r["input"], r["output"])
    return {"batch": part, "n": len(answers), "cost_usd": spent / 2e6}


def load(part, root=d.RAW):
    folder = root / str(part)
    final = read(folder / "final.json")
    digest = release.F(folder / "answers.json")
    if (
        d.plan(part) != read(folder / "intent.json")
        or digest != read(folder / "digest.json")
        or final["state"] != "ended"
        or final["counts"]["succeeded"] != len(d.cells(part))
    ):
        raise ValueError("Local provenance mismatch")
    answers = read(folder / "answers.json")
    meta = {
        **stats(part, answers),
        "sha256": digest,
        "started": final["created"][:10],
        "ended": final["ended"][:10],
    }
    return answers, meta


def guard(part, root=d.RAW):
    if part not in range(len(PINS)):
        raise ValueError("Invalid stage")
    if any((root / str(k)).exists() for k in range(part, len(PINS))):
        raise FileExistsError(
            "Order already attempted. Inspect provider status without resubmission."
        )
    plan = validate()["batches"][part]
    spent = sum(load(k, root)[1]["cost_usd"] for k in range(part))
    if spent + plan["reserve_usd"] > d.LIMIT:
        raise ValueError("Insufficient budget. Leave this panel incomplete.")
    return plan


def summary(part, job):
    if sum(job["request_counts"].values()) != len(d.cells(part)):
        raise ValueError("Wrong server count")
    return {
        "batch": part,
        "state": job["processing_status"],
        "counts": job["request_counts"],
        "created": job["created_at"],
        "ended": job.get("ended_at"),
    }


def submit(part, root=d.RAW):
    plan = guard(part, root)
    requests = [d.request(c) for c in d.order(part)]
    if original.digest(requests) != PINS[part]:
        raise ValueError("Order changed")
    folder = root / str(part)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    batch.write_once(folder / "intent.json", plan)
    job = batch.ant("create", data={"requests": requests})
    batch.write_once(folder / "receipt.json", job)
    return summary(part, job)


def reduce_results(part, items):
    expected = {d.key(row): row for row in d.cells(part)}
    data = {}
    for entry in items:
        key = entry["custom_id"]
        if key not in expected or key in data:
            raise ValueError("Unexpected or duplicate result")
        result = entry["result"]
        if result["type"] != "succeeded":
            raise ValueError("Unsuccessful result")
        msg = result["message"]
        u = msg["usage"]
        if (
            u.get("cache_creation_input_tokens")
            or u.get("cache_read_input_tokens")
            or any((u.get("server_tool_use") or {}).values())
        ):
            raise ValueError("Unexpected billing")
        if any(k["type"] not in ("text", "thinking", "redacted_thinking") for k in msg["content"]):
            raise ValueError("Unexpected block")
        data[key] = {
            "input": u["input_tokens"],
            "output": u["output_tokens"],
            "model": msg["model"],
            "stop": msg["stop_reason"],
            "state": "succeeded",
            "text": "".join(k["text"] for k in msg["content"] if k["type"] == "text"),
        }
    stats(part, data)
    return {k: data[k] for k in sorted(data)}


def collect(part, root=d.RAW):
    folder = root / str(part)
    if (folder / "digest.json").exists():
        return load(part, root)[1]
    if read(folder / "intent.json") != validate()["batches"][part]:
        raise ValueError("Request plan changed")
    identifier = read(folder / "receipt.json")["id"]
    job = batch.ant("retrieve", batch=identifier)
    if job["id"] != identifier:
        raise ValueError("Provider ID differs")
    state = summary(part, job)
    if state["state"] != "ended" or state["counts"]["succeeded"] != len(d.cells(part)):
        return state
    answers = reduce_results(part, batch.ant("results", batch=identifier))
    for name, obj in (("answers", answers), ("final", state)):
        path = folder / (name + ".json")
        if not path.exists():
            batch.write_once(path, obj)
        if read(path) != obj:
            raise ValueError("Stored records changed")
    batch.write_once(folder / "digest.json", release.F(folder / "answers.json"))
    return load(part, root)[1]


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--submit", type=int, choices=range(4), help="Place one paid stage via ant")
    m.add_argument("--collect", type=int, choices=range(4), help="Read one existing stage")
    opts = p.parse_args()
    if opts.submit is not None:
        print(json.dumps(submit(opts.submit)))
    elif opts.collect is not None:
        print(json.dumps(collect(opts.collect)))
    else:
        print(json.dumps(validate()))
