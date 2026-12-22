"""One explicit paid follow-up with a fixed request list and a persistent submission lock."""

import argparse
import json
import os

from experiments.replication import design as bank
from experiments.shift import batch, release
from experiments.shift import design as main

from . import design as d

EXPECTED = "913b8ff269c8ff4c10d84f442968c0479eab0c8e1da654eaf2388db25d5d2945"


def summary(job):
    if sum(job["request_counts"].values()) != len(d.cells()):
        raise ValueError("Server job size differs from the plan")
    return {
        "state": job["processing_status"],
        "counts": job["request_counts"],
        "created": job["created_at"],
        "ended": job.get("ended_at"),
    }


def validate():
    plan = d.plan()
    if not 0 < plan["reserved_usd"] <= 21 or plan["sha256"] != EXPECTED:
        raise ValueError("Demand or schedule differs")
    first = json.loads((main.OUT / release.NAMES[5]).read_text())
    if first["cost_usd"] + plan["reserved_usd"] > main.BUDGET:
        raise ValueError("Study budget exceeded")
    return plan


def submit(root=d.RAW):
    plan = validate()
    if root.exists():
        raise FileExistsError("Directory reserved. Inspect the existing order without repeating.")
    requests = [d.request(row) for row in d.order()]
    if main.digest(requests) != EXPECTED:
        raise ValueError("Changed request sequence")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    batch.write_once(root / "intent.json", plan)
    job = batch.ant("create", data={"requests": requests})
    batch.write_once(root / "receipt.json", job)
    return summary(job)


def reduce_results(rows):
    expected = {d.key(q): q for q in d.cells()}
    results = {}
    for record in rows:
        k = record["custom_id"]
        if k not in expected or k in results:
            raise ValueError("Wrong or duplicate custom ID")
        t = record["result"]
        if t["type"] != "succeeded":
            raise ValueError("Non-success status in batch. Do not resubmit completed IDs.")
        msg = t["message"]
        usage = msg["usage"]
        if any(
            usage.get(c) for c in ("cache_read_input_tokens", "cache_creation_input_tokens")
        ) or (any((usage.get("server_tool_use") or {}).values())):
            raise ValueError("Unexpected cache or tool calls")
        if any(x["type"] not in ("text", "thinking", "redacted_thinking") for x in msg["content"]):
            raise ValueError("Unexpected response type")
        results[k] = {
            "model": msg["model"],
            "input": usage["input_tokens"],
            "output": usage["output_tokens"],
            "state": "succeeded",
            "stop": msg["stop_reason"],
            "usage": usage,
            "text": "".join(x["text"] for x in msg["content"] if x["type"] == "text"),
        }
    audit(results)
    return {k: results[k] for k in sorted(results)}


def audit(data):
    if set(data) != {d.key(c) for c in d.cells()}:
        raise ValueError("Mismatched results")
    spent = 0
    for row in d.cells():
        model, _i, _s, limit, _p = row
        r = data[d.key(row)]
        if (
            r["model"] != main.IDS[model]
            or r["state"] != "succeeded"
            or r["stop"] not in ("end_turn", "max_tokens", "refusal")
            or not isinstance(r["text"], str)
            or not 0 < r["input"] <= main.RESERVE_INPUT
            or not 0 <= r["output"] <= limit
        ):
            raise ValueError("Unexpected reply or service setting")
        spent += main.half_micros(model, r["input"], r["output"])
    if spent / 2e6 > 21:
        raise ValueError("Over budget")
    return {
        "requests": len(data),
        "usd": spent / 2e6,
        "empty": sum(not r["text"].strip() for r in data.values()),
        "max_tokens": sum(r["stop"] == "max_tokens" for r in data.values()),
        "refused": sum(r["stop"] == "refusal" for r in data.values()),
    }


def load(root=d.RAW):
    def get(name):
        return json.loads((root / (name + ".json")).read_text())

    raw = get("answers")
    report = get("final")
    if (
        get("intent") != validate()
        or report["state"] != "ended"
        or report["counts"]["succeeded"] != len(d.cells())
        or get("digest") != bank.core.file_hash(root / "answers.json")
    ):
        raise ValueError("Mismatched local experiment")
    stats = audit(raw)
    return raw, {
        "plan": d.plan(),
        "sha256": get("digest"),
        "usage": stats,
        "start_date": report["created"][:10],
        "end_date": report["ended"][:10],
    }


def collect(root=d.RAW):
    if (root / "digest.json").exists():
        return load(root)[1]["usage"]
    if json.loads((root / "intent.json").read_text()) != validate():
        raise ValueError("Original plan differs")
    batch_id = json.loads((root / "receipt.json").read_text())["id"]
    job = batch.ant("retrieve", batch=batch_id)
    if job["id"] != batch_id:
        raise ValueError("Job mismatch")
    info = summary(job)
    if info["state"] != "ended" or info["counts"]["succeeded"] != len(d.cells()):
        return info
    answers = reduce_results(batch.ant("results", batch=batch_id))
    for name, value in (("answers", answers), ("final", info)):
        p = root / (name + ".json")
        if not p.exists():
            batch.write_once(p, value)
        if json.loads(p.read_text()) != value:
            raise ValueError("Different results on second read")
    batch.write_once(root / "digest.json", bank.core.file_hash(root / "answers.json"))
    return load(root)[1]["usage"]


def main_cli():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--submit", action="store_true", help="Place the paid Batch API order via ant"
    )
    action.add_argument("--collect", action="store_true", help="Save responses when complete")
    args = p.parse_args()
    result = submit() if args.submit else collect() if args.collect else validate()
    print(json.dumps(result))


if __name__ == "__main__":
    main_cli()
