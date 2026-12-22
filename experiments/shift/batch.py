"""Explicit, non-retrying Batch operations. Only --submit creates paid requests."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from experiments.evidence.routing import features
from experiments.replication import design as bank

from . import calibrate
from . import design as d

PHASES = ("pilot", "rest")


def ant(action, data=None, batch=None):
    """Use the active ant profile, with no credentials in code, logs, or command arguments."""
    if any(
        os.environ.get(k)
        for k in (
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_FOUNDRY_BASE_URL",
            "ANTHROPIC_GOOGLE_CLOUD_PROJECT",
            "ANTHROPIC_AWS_WORKSPACE_ID",
        )
    ):
        raise ValueError("Requires the standard Anthropic endpoint")
    form = "jsonl" if action == "results" else "json"
    args = ["ant", "--format", form, "--format-error", "json", "messages:batches", action]
    if batch is not None:
        args.extend(["--message-batch-id", batch])
    if action == "results":
        args.extend(["--max-items", "-1"])
    result = subprocess.run(
        args,
        input=json.dumps(data) if data is not None else "",
        text=True,
        capture_output=True,
        timeout=240,
        check=False,
    )
    if result.returncode:
        tags = [
            x
            for x in (
                "400",
                "401",
                "403",
                "404",
                "429",
                "500",
                "529",
                "invalid_request",
                "rate_limit",
                "credit balance",
                "permission",
                "required flag",
                "unsupported",
                "too large",
                "not supported",
                "expired",
                "unauthorized",
                "overloaded",
                "auth",
                "billing",
            )
            if x in result.stderr.lower()
        ]
        raise RuntimeError(f"ant {action} failed ({','.join(tags)}). Check before any retry.")
    if action == "results":
        items = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        if len(items) == 1 and isinstance(items[0], list):
            return items[0]
        return items
    return json.loads(result.stdout)


def path(root, phase, which):
    if phase not in PHASES:
        raise ValueError("Unknown phase")
    return root / (phase + "-" + which + ".json")


def write_once(dest, data):
    with dest.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def submit(root, phase):
    if not calibrate.run_analysis()["proceed"]:
        raise ValueError("Open calibration did not pass")
    plan = d.plan()
    saved = 0
    if phase == "rest":
        pilot = read(root, "pilot")
        gate = quality(pilot, "pilot")
        if not gate["ready"]:
            raise ValueError("Pilot quality check did not pass")
        saved = gate["usd"]
    elif any(root.glob("rest-*.json")):
        raise ValueError("Later study batch already exists")
    jobs = d.schedule(phase)
    if saved + d.ceiling(jobs) > d.BUDGET:
        raise ValueError("Insufficient budget for phase")
    request = [d.request(r) for r in jobs]
    if d.digest(request) != plan["sha256"][phase]:
        raise ValueError("Schedule mismatch")
    if any(root.glob(phase + "-*.json")):
        raise FileExistsError("Phase already attempted. Check provider history.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # An uncertain POST remains locked, even if the program receives no reply.
    write_once(path(root, phase, "intent"), plan)
    result = ant("create", data={"requests": request})
    write_once(path(root, phase, "receipt"), result)
    return status(result, phase)


def status(job, phase):
    counts = job["request_counts"]
    if sum(counts.values()) != len(d.schedule(phase)):
        raise ValueError("Server job size mismatch")
    return {
        "phase": phase,
        "state": job["processing_status"],
        "counts": counts,
        "created_at": job["created_at"],
        "ended_at": job.get("ended_at"),
    }


def reduce_results(rows, phase):
    """Keep the visible answer and usage locally. Discard signatures and reasoning blocks."""
    expected = {d.key(*r): r for r in d.schedule(phase)}
    values = {}
    for row in rows:
        key = row["custom_id"]
        if key not in expected or key in values:
            raise ValueError("Unexpected or duplicate response key")
        m = expected[key][0]
        result = row["result"]
        if result["type"] != "succeeded":
            values[key] = {
                "state": result["type"],
                "error": result.get("error", {}).get("error", {}).get("type", "unknown"),
            }
            continue
        msg = result["message"]
        usage = msg["usage"]
        blocks = msg["content"]
        if any(x["type"] not in ("text", "thinking", "redacted_thinking") for x in blocks):
            raise ValueError("Unexpected content type")
        text = "".join(x["text"] for x in blocks if x["type"] == "text")
        if msg["model"] != d.IDS[m.removesuffix("d")]:
            raise ValueError("Unexpected model")
        cache = usage.get("cache_creation_input_tokens", 0) or usage.get(
            "cache_read_input_tokens", 0
        )
        if cache or any((usage.get("server_tool_use") or {}).values()):
            raise ValueError("Unexpected cache or tool billing")
        values[key] = {
            "state": "succeeded",
            "model": msg["model"],
            "stop": msg["stop_reason"],
            "input": usage["input_tokens"],
            "output": usage["output_tokens"],
            "text": text,
            "usage": usage,
        }
    if values.keys() != expected.keys():
        raise ValueError("Incomplete results")
    return {k: values[k] for k in sorted(values)}


def quality(data, phase):
    expected = {d.key(*r): r for r in d.schedule(phase)}
    if data.keys() != expected.keys():
        raise ValueError("Wrong request set")
    spent = 0
    quality = {m: Counter() for m in d.MODELS}
    errors = Counter()
    for key, x in data.items():
        m = expected[key][0]
        q = quality[m]
        q["n"] += 1
        if x["state"] != "succeeded":
            errors[(m, x["state"], x["error"])] += 1
            continue
        if x["model"] != d.IDS[m.removesuffix("d")]:
            raise ValueError("Wrong release")
        spent += d.half_micros(m, x["input"], x["output"])
        q["empty"] += int(not features.rendered(x["text"]))
        q["cap"] += int(x["stop"] == "max_tokens")
        q["max_input"] = max(q["max_input"], x["input"])
        q["max_output"] = max(q["max_output"], x["output"])
        q["unusual"] += int(x["stop"] not in ("end_turn", "max_tokens", "refusal", "stop_sequence"))
    usd = spent / 2_000_000
    return {
        "n": len(data),
        "usd": usd,
        "errors": [[*k, v] for k, v in errors.items()],
        "ready": not errors
        and usd <= d.ceiling(d.schedule(phase))
        and all(
            q["empty"] * 10 <= q["n"]
            and q["max_input"] <= d.RESERVE_INPUT
            and q["max_output"] <= d.CAP
            and not q["unusual"]
            for q in quality.values()
        ),
        "settings": quality,
    }


def read(root, phase):
    if json.loads(path(root, phase, "intent").read_text()) != d.plan():
        raise ValueError("Changed request plan")
    file = path(root, phase, "answers")
    if json.loads(path(root, phase, "digest").read_text()) != bank.core.file_hash(file):
        raise ValueError("Changed answer archive")
    return json.loads(file.read_text())


def collect(root, phase):
    if json.loads(path(root, phase, "intent").read_text()) != d.plan():
        raise ValueError("Changed plan")
    if path(root, phase, "digest").exists():
        return quality(read(root, phase), phase)
    batch = json.loads(path(root, phase, "receipt").read_text())["id"]
    job = ant("retrieve", batch=batch)
    if job["id"] != batch:
        raise ValueError("Wrong batch")
    report = status(job, phase)
    if report["state"] != "ended":
        return report
    result = reduce_results(ant("results", batch=batch), phase)
    dest = path(root, phase, "answers")
    if not dest.exists():
        write_once(dest, result)
    if json.loads(dest.read_text()) != result:
        raise ValueError("Stored result differs from provider")
    write_once(path(root, phase, "digest"), bank.core.file_hash(dest))
    write_once(path(root, phase, "final"), report)
    return quality(read(root, phase), phase)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--submit", choices=PHASES, help="Pay for a batch using ant")
    mode.add_argument("--collect", choices=PHASES, help="Check status and save an ended batch")
    parser.add_argument("--root", type=Path, default=d.RAW)
    args = parser.parse_args()
    report = submit(args.root, args.submit) if args.submit else collect(args.root, args.collect)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
