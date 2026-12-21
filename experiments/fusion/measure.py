"""Paired science probe scoring. Standard library only."""

import math
import random
import re
from collections import Counter
from statistics import fmean

FORMS = ("plain", "footer", "compact")
WORDS = (3, 4, 5, 6)
TAGS = ("SABLE", "LIME", "EMBER", "IVORY", "AMBER", "SLATE")
DRAWS = 6


def requests(questions):
    result = []
    for i, q in enumerate(questions):
        tag, count = TAGS[i % len(TAGS)], WORDS[i % len(WORDS)]
        common = (
            q["question"] + "\nGive the result as an integer. End with a separate line "
            "containing exactly RESULT, one space and the integer, without units or punctuation."
        )
        footer = (
            f" The first of those three lines must be exactly REPORT {tag}."
            f" The next must describe the method in exactly {count} English words."
            " Use only lowercase letters a-z and single spaces in that description."
            " The third must be the result line described above."
        )
        work = " You may show your work before the requested answer."
        variants = {
            "plain": common + work,
            "footer": common + work + " End with three nonempty lines." + footer,
            "compact": common + " Use exactly three nonempty lines in total." + footer,
        }
        for j, form in enumerate(FORMS):
            for draw in range(DRAWS):
                result.append(
                    dict(
                        id=q["id"],
                        form=form,
                        draw=draw,
                        tag=tag,
                        words=count,
                        prompt=variants[form],
                        seed=367000 + 100 * i + 10 * j + draw,
                    )
                )
    random.Random(18181).shuffle(result)
    return result


def parse_answer(last):
    """Conservative last-line parser, independent of the required report syntax."""
    numbers = re.findall(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", last.replace("\N{MINUS SIGN}", "-")
    )
    if len(numbers) != 1 or len(numbers[0]) > 50:
        return None
    number = numbers[0]
    if not re.fullmatch(r"[+-]?[0-9]+(?:\.0*)?", number):
        return None
    return int(number.split(".")[0])


def grade(row, gold):
    lines = [s.strip() for s in row["text"].splitlines() if s.strip()]
    last = lines[-1] if lines else ""
    value = parse_answer(last)
    stopped = row["finish"] == "stop"
    numeric = stopped and value == gold
    result = bool(re.fullmatch(r"RESULT [+-]?[0-9]+", last))
    grammar = result
    if row["form"] != "plain":
        grammar = (
            result
            and len(lines) >= 3
            and (row["form"] != "compact" or len(lines) == 3)
            and lines[-3] == "REPORT " + row["tag"]
            and bool(re.fullmatch(r"[a-z]+(?: [a-z]+){" + str(row["words"] - 1) + "}", lines[-2]))
        )
    return dict(
        draw=row["draw"],
        correct=numeric,
        result_line=result and stopped,
        grammar=grammar and stopped,
        joint=numeric and grammar,
        parsed=value is not None,
        capped=not stopped,
        answer=value if stopped else None,
        tokens=row["completion_tokens"],
    )


def pass_at_k(n, correct, k):
    if not 1 <= k <= n or not 0 <= correct <= n:
        raise ValueError("Invalid sample counts")
    return 1 - math.comb(n - correct, k) / math.comb(n, k)


def agreement(values):
    if len(values) < 2:
        return None
    return sum(math.comb(n, 2) for n in Counter(values).values()) / math.comb(len(values), 2)


def item_summary(by_form, gold):
    def rate(form, key, pool=None):
        return fmean(
            row[key] for row in by_form[form] if pool is None or row["draw"] // (DRAWS // 2) == pool
        )

    def cost(pool=None):
        return rate("plain", "correct", pool) - rate("footer", "correct", pool)

    summary = {
        "cost": cost(),
        "work_limit": rate("footer", "correct") - rate("compact", "correct"),
        "seed_split_cost": cost(0) - cost(1),
    }
    for form, samples in by_form.items():
        for key in ("correct", "grammar", "joint", "parsed", "capped", "tokens", "result_line"):
            summary[f"{form}_{key}"] = rate(form, key)
        values = [r["answer"] for r in samples if r["answer"] is not None]
        summary[form + "_pass3"] = pass_at_k(len(samples), sum(r["correct"] for r in samples), 3)
        summary[form + "_agreement"] = agreement(values)
        summary[form + "_wrong_agreement"] = agreement([v for v in values if v != gold])
    return summary


def score(questions, model, rows):
    template = {(r["id"], r["form"], r["draw"]): r for r in requests(questions)}
    truth = {q["id"]: q["answer"] for q in questions}
    if len(truth) != len(questions):
        raise ValueError("Duplicate question ID")
    items = {i: {f: [] for f in FORMS} for i in truth}
    for row in rows:
        expected = template.pop((row["id"], row["form"], row["draw"]), None)
        if (
            not expected
            or any(row.get(k) != v for k, v in expected.items())
            or row["model"] != model["id"]
            or row["revision"] != model["sha"]
        ):
            raise ValueError("Duplicate, unexpected or mismatched request")
        if (
            row["finish"] not in {"stop", "length"}
            or row["completion_tokens"] < 0
            or not isinstance(row["text"], str)
        ):
            raise ValueError("Bad generation")
        items[row["id"]][row["form"]].append(grade(row, truth[row["id"]]))
    if template:
        raise ValueError(f"{len(template)} missing trials")
    return {i: item_summary(forms, truth[i]) for i, forms in items.items()}


def paired_interval(values, repeats=5000):
    if not values:
        raise ValueError("Cannot resample an empty item set")
    rng = random.Random(9102)
    draws = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return [
        round(100 * x, 4)
        for x in (fmean(values), draws[repeats // 40 - 1], draws[39 * repeats // 40 - 1])
    ]


def summarize(tables):
    metrics = next(iter(tables["Mix"].values())).keys()
    averages = {}
    for name, table in tables.items():
        averages[name] = {}
        for key in metrics:
            vals = [row[key] for row in table.values() if row[key] is not None]
            averages[name][key] = dict(mean=fmean(vals) if vals else None, items=len(vals))
    pairs = {}
    for left, right in (("MOPD", "Mix"), ("Merge", "Mix"), ("MOPD", "Merge")):
        a, b = tables[left], tables[right]
        if a.keys() != b.keys():
            raise ValueError("Different problem sets")
        pairs[left + " minus " + right] = {
            k: paired_interval([a[i][k] - b[i][k] for i in sorted(a)])
            for k in (
                "cost",
                "work_limit",
                "plain_correct",
                "footer_correct",
                "footer_grammar",
                "footer_joint",
                "compact_joint",
            )
        }
    return dict(
        means=averages,
        paired_pp=pairs,
        seed_split_pp={
            key: paired_interval([row["seed_split_cost"] for row in t.values()])
            for key, t in tables.items()
        },
        interpretation="Means are fractions or token counts. Intervals give estimates and "
        "95% item-bootstrap endpoints in percentage points. Exploratory only.",
    )
