"""Reading and writing records.jsonl."""

import json
import os
import sys
from pathlib import Path
from typing import Any, TextIO


class RecordsError(ValueError):
    pass


def read_records(path: Path) -> list[dict[str, Any]]:
    """Return records in file order, the last one per key winning. A truncated final line
    (an interrupted write) is dropped with a notice; a bad line anywhere else is an error."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    latest: dict[str, dict[str, Any]] = {}
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == len(lines) - 1:
                print(f"note: ignoring truncated last line of {path}", file=sys.stderr)
                break
            raise RecordsError(f"{path}:{index + 1}: invalid JSON ({exc.msg})") from exc
        latest.pop(record["key"], None)  # re-insert so order follows the latest write
        latest[record["key"]] = record
    return list(latest.values())


def rewrite_records(path: Path, records: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_record(handle: TextIO, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
