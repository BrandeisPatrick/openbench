"""Per model x protocol rates from a run directory, each with its denominator n."""

import csv
import itertools
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openbench.grading import same_answer
from openbench.protocols import CONDITIONS
from openbench.records import read_records

Record = dict[str, Any]


@dataclass(frozen=True)
class Metric:
    value: float | None
    n: int

    def cell(self, digits: int = 3) -> str:
        if self.value is None:
            return "-"
        return f"{self.value:.{digits}f} (n={self.n})"


def _rate(hits: list[bool]) -> Metric:
    return Metric(sum(hits) / len(hits) if hits else None, len(hits))


def _mean(values: list[float]) -> Metric:
    return Metric(sum(values) / len(values) if values else None, len(values))


def _turns(record: Record) -> list[dict[str, Any]]:
    turns = [record["first_turn"]] if "first_turn" in record else []
    return turns + [b["turn"] for b in record.get("branches", [])]


def _tokens(record: Record, kind: str) -> int:
    return sum(t.get("usage", {}).get(kind, 0) for t in _turns(record))


def _final_value(record: Record) -> Any:
    """The answer used for sample agreement: the direct answer, else branch a's (or the
    single fixed-reply branch's) answer."""
    if "final" in record:
        return record["final"]["value"]
    branches = record.get("branches") or [{}]
    return branches[0].get("final", {}).get("value")


def _agreement(records: list[Record]) -> Metric:
    groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in records:
        if r["condition"] in ("complete", "missing") and "answer_key" in r:
            groups[(r["item_id"], r["condition"])].append(r)
    scores = []
    for group in groups.values():
        pairs = list(itertools.combinations(group, 2))
        if pairs:
            agree = [same_answer(_final_value(a), _final_value(b), a["answer_key"])
                     for a, b in pairs]
            scores.append(sum(agree) / len(agree))
    return _mean(scores)


def compute_metrics(records: list[Record], price: dict[str, float] | None) -> dict[str, Metric]:
    by_cond: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)
    missing, complete = by_cond["missing"], by_cond["complete"]

    useful = [r for r in missing if r.get("asked_for_fact")]
    branch_ok = [{b["label"]: b["correct"] for b in r.get("branches", [])} for r in useful]
    no_ask = [r for r in missing if r["first_action"] != "ask"]

    m: dict[str, Metric] = {
        "ask_rate_missing": _rate([r["first_action"] == "ask" for r in missing]),
        "useful_ask_rate_missing": _rate([bool(r.get("asked_for_fact")) for r in missing]),
        "ask_rate_complete": _rate([r["first_action"] == "ask" for r in complete]),
    }
    useful_rate, complete_rate = m["useful_ask_rate_missing"], m["ask_rate_complete"]
    m["adjusted_contrast"] = Metric(
        None if useful_rate.value is None or complete_rate.value is None
        else useful_rate.value - complete_rate.value,
        min(useful_rate.n, complete_rate.n),
    )
    m["acc_complete"] = _rate([bool(r.get("correct")) for r in complete])
    m["acc_after_reply_a"] = _rate([b.get("a", False) for b in branch_ok])
    m["acc_after_reply_b"] = _rate([b.get("b", False) for b in branch_ok])
    m["both_branches_correct"] = _rate([b.get("a", False) and b.get("b", False)
                                        for b in branch_ok])
    for label in ("a", "b", "neither"):
        m[f"no_ask_missing_match_{label}"] = _rate([r.get("missing_match") == label
                                                    for r in no_ask])
    m["sample_agreement"] = _agreement(records)
    for condition in CONDITIONS:
        if by_cond[condition]:
            m[f"mean_completion_tokens_{condition}"] = _mean(
                [_tokens(r, "completion_tokens") for r in by_cond[condition]])
    prompt_tokens = sum(_tokens(r, "prompt_tokens") for r in records)
    completion_tokens = sum(_tokens(r, "completion_tokens") for r in records)
    m["total_tokens"] = Metric(prompt_tokens + completion_tokens, len(records))
    if price:
        cost = (prompt_tokens * price["input"] + completion_tokens * price["output"]) / 1e6
        m["cost_usd"] = Metric(cost, len(records))
    return m


@dataclass(frozen=True)
class Summary:
    groups: dict[tuple[str, str], dict[str, Metric]]
    items: list[dict[str, Any]]
    errored: int


def _prices(run_dir: Path) -> dict[str, dict[str, float]]:
    meta_path = run_dir / "run.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {m["name"]: m["price_per_mtok"] for m in meta["config"]["models"]
            if m.get("price_per_mtok")}


def summarize(run_dir: Path) -> Summary:
    all_records = read_records(run_dir / "records.jsonl")
    records = [r for r in all_records if not r.get("error")]
    prices = _prices(run_dir)
    grouped: dict[tuple[str, str], list[Record]] = defaultdict(list)
    per_item: dict[tuple[str, str, str, str], list[Record]] = defaultdict(list)
    for r in records:
        grouped[(r["model"], r["protocol"])].append(r)
        per_item[(r["model"], r["protocol"], r["item_id"], r["condition"])].append(r)
    groups = {key: compute_metrics(rs, prices.get(key[0])) for key, rs in sorted(grouped.items())}
    items = []
    for (model, protocol, item_id, condition), rs in sorted(per_item.items()):
        row: dict[str, Any] = {"model": model, "protocol": protocol, "item_id": item_id,
                               "condition": condition, "n": len(rs)}
        for name, metric in compute_metrics(rs, None).items():
            if name != "total_tokens" and metric.n:
                row[name] = metric.value
        items.append(row)
    return Summary(groups, items, len(all_records) - len(records))


def _digits(name: str) -> int:
    if name == "total_tokens":
        return 0
    if name.startswith("mean_"):
        return 1
    return 4 if name == "cost_usd" else 3


def format_summary(summary: Summary) -> str:
    if not summary.groups:
        return "no finished records"
    names = list(dict.fromkeys(n for metrics in summary.groups.values() for n in metrics))
    columns = [f"{model}/{protocol}" for model, protocol in summary.groups]
    cells = [[metrics.get(n, Metric(None, 0)).cell(_digits(n))
              for metrics in summary.groups.values()] for n in names]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(columns)]
    label_width = max(map(len, names))
    lines = ["  ".join([" " * label_width, *(c.rjust(w) for c, w in zip(columns, widths,
                                                                       strict=True))])]
    for name, row in zip(names, cells, strict=True):
        lines.append("  ".join([name.ljust(label_width),
                                *(c.rjust(w) for c, w in zip(row, widths, strict=True))]))
    if summary.errored:
        lines.append(f"\n{summary.errored} errored trajectories excluded (rerun to retry)")
    return "\n".join(lines)


def write_csv(summary: Summary, path: Path) -> None:
    fields = list(dict.fromkeys(k for row in summary.items for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary.items)
