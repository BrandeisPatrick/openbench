"""Optional, local reconstruction from the pinned Parquet archives. No API or LM calls."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

from .cases import NOUNS, examples
from .checker import is_number
from .design import ROOT, file_hash

ARCHIVE = ROOT / "archive.json"
COLUMNS = (
    "source",
    "question_type",
    "problem_is_valid",
    "solution_is_valid",
    "generations_count",
    "correctness",
)
GRADES = ("math_verify_answer", "llama_verification", "math_verify_reparsed_answer")
HEADER = ("shard", "source", "kind", "both_valid", "k", "machine", "llama", "reparsed", "rows")


def bits(values):
    if any(v is not None and type(v) is not bool for v in values):
        raise ValueError("Unexpected label type")
    return "".join("x" if v is None else str(int(v)) for v in values)


def summarize(shard, batch):
    out = Counter()
    for row in batch:
        flags = int(row["problem_is_valid"] == row["solution_is_valid"] == "Yes")
        n = row["generations_count"]
        labels = [bits(row["correctness"][g]) for g in GRADES]
        if any(len(x) != n for x in labels) or n not in range(1, 9):
            raise ValueError("Unaligned grades")
        out[shard, row["source"], row["question_type"], flags, n, *labels] += 1
    return out


def encode(header, rows):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return f.getvalue().encode("utf8")


def pack(counts):
    body = encode(HEADER, [(*k, v) for k, v in sorted(counts.items())])
    return body, gzip.compress(body, mtime=0)


def exposure(rows):
    """These are lexical opportunities in the available data, never sampled rollout counts."""
    words = set(sum(NOUNS, ()))
    probes = {r.question for r in examples()}
    counts = Counter()
    for question, reference in rows:
        summary = set(re.findall(r"[a-z]+", question.lower()))
        answers = set(re.findall(r"[a-z]+", reference.lower()))
        values = summary & words
        for group in ("total", *(sorted(values)), *(["any"] if values else [])):
            counts[group, "all"] += 1
            counts[group, "numeric"] += int(is_number(reference))
            counts[group, "reference"] += int(
                bool(answers & words) if group in ("total", "any") else group in answers
            )
            counts[group, "duplicate"] += int(question in probes)
        for side in (0, 1):
            if any(p[side] in values for p in NOUNS):
                counts[f"side{side}", "all"] += 1
                counts[f"side{side}", "numeric"] += int(is_number(reference))
    groups = ["total", "any", "side0", "side1", *sorted(words)]
    return encode(
        ("label", "questions", "numeric_reference", "noun_in_reference", "exact_matches"),
        [
            (
                x,
                counts[x, "all"],
                counts[x, "numeric"],
                counts[x, "reference"] if not x.startswith("side") else "",
                counts[x, "duplicate"] if not x.startswith("side") else "",
            )
            for x in groups
        ],
    )


def training_rows(path):
    import pyarrow.parquet as pq

    def rows():
        pf = pq.ParquetFile(path, pre_buffer=False)
        for batch in pf.iter_batches(
            2048, columns=["extra_info.question", "reward_model.ground_truth"], use_threads=False
        ):
            for row in batch.to_pylist():
                yield row["extra_info"]["question"], row["reward_model"]["ground_truth"]

    return rows()


def read_training(path):
    return exposure(training_rows(path))


def frequencies(path):
    counts = Counter()
    for _, gold in training_rows(path):
        counts["all"] += 1
        counts["numeric"] += int(is_number(gold))
        counts["contains_box"] += int(r"\boxed" in gold)
    return encode(("key_type", "n"), sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openr1", type=Path, help="Dataset root with data/train-*.parquet")
    parser.add_argument("--training", type=Path, help="HKUST train.parquet")
    args = parser.parse_args()
    if not (args.openr1 or args.training):
        parser.error("Specify at least one archive")
    manifest = json.loads(ARCHIVE.read_text())
    if args.openr1:
        import pyarrow.parquet as pq

        counts = Counter()
        for i, file in enumerate(manifest["r1"]["files"]):
            f = args.openr1 / file["path"]
            if file_hash(f) != file["sha256"]:
                raise ValueError(file["path"])
            pf = pq.ParquetFile(f, pre_buffer=False)
            for b in pf.iter_batches(2048, columns=COLUMNS, use_threads=False):
                counts.update(summarize(i, b.to_pylist()))
        raw, _ = pack(counts)
        if hashlib.sha256(raw).hexdigest() != manifest["r1"]["counts_plain_sha256"]:
            raise ValueError("Different summary")
        print("Verified the selected grade columns.")
    if args.training:
        if file_hash(args.training) != manifest["training"]["sha256"]:
            raise ValueError("Changed DeepScaleR file")
        if read_training(args.training) != (ROOT / "exposure.csv").read_bytes():
            raise ValueError("Different exposure counts")
        if frequencies(args.training) != (ROOT / "key_formats.csv").read_bytes():
            raise ValueError("Different key formats")
        print("Verified the released question counts.")


if __name__ == "__main__":
    main()
