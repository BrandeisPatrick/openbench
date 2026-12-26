"""Rebuild the probe addresses from local OpenR1-Math-Raw shards in their original order."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ..graders.collect import ARCHIVE, COLUMNS, GRADES, bits, encode, pack, summarize
from ..graders.design import file_hash

ROOT = Path(__file__).parent
HEADER = (
    "shard",
    "row",
    "source",
    "k",
    "machine",
    "llama",
    "reparsed",
    "original",
    "updated_key",
    "stable",
)
FILES = json.loads(ARCHIVE.read_text())["r1"]["files"]


def full(m, j):
    """All four outcomes appear in one row. Call only for complete binary labels."""
    return len(set(zip(m, j, strict=True))) == 4


def flags(m, j, r):
    if "x" in m + j + r:
        return (0, 0, 0)
    first = full(m, j)
    return (int(first), int(full(r, j)), int(first and m == r))


def rebuild(load, questions=None):
    """Return an address list. A loader supplies one ParquetFile at a time."""
    rows = []
    for shard, entry in enumerate(FILES):
        pf = load(shard, entry)
        seen = Counter()
        n = 0
        columns = COLUMNS if questions is None else (*COLUMNS, "problem", "answer")
        for batch in pf.iter_batches(1536, columns=columns, use_threads=False):
            records = batch.to_pylist()
            seen.update(summarize(shard, records))
            for offset, record in enumerate(records, start=n):
                k = record["generations_count"]
                if k < 4:
                    continue
                labels = tuple(bits(record["correctness"][g]) for g in GRADES)
                mask = flags(*labels)
                if any(mask):
                    rows.append((shard, offset, record["source"], k, *labels, *mask))
                if mask[2] and questions is not None:
                    questions.append(
                        {
                            "prompt": f"{shard}:{offset}",
                            "problem": record["problem"],
                            "reference": record["answer"],
                        }
                    )
            n += len(records)
        if n != entry["rows"] or hashlib.sha256(pack(seen)[0]).hexdigest() != entry["grade_hash"]:
            raise ValueError(f"Grade archive differs in shard {shard}")
    return encode(HEADER, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Local root with data/train-*.parquet"
    )
    parser.add_argument("--output", type=Path, help="New CSV to create after hash checks")
    parser.add_argument(
        "--questions",
        type=Path,
        help="New local JSONL of screened problems and original reference answers",
    )
    args = parser.parse_args()
    import pyarrow.parquet as pq

    def load(_i, entry):
        path = args.dataset / entry["path"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError(f"Wrong file or order in {path}")
        return pq.ParquetFile(path, pre_buffer=False)

    questions = [] if args.questions else None
    raw = rebuild(load, questions)
    if raw != (ROOT / "addresses.csv").read_bytes():
        raise ValueError("Index does not match the pinned data")
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(raw)
    if args.questions:
        with args.questions.open("x", encoding="utf-8") as stream:
            for item in questions:
                print(json.dumps(item, ensure_ascii=False), file=stream)
    print(f"Verified {len(raw.splitlines()) - 1} addresses in {len(FILES)} full shards.")


if __name__ == "__main__":
    main()
