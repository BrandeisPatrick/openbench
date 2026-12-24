"""Exact comparisons of explicitly constructed selectors on observed OpenR1 grades."""

from collections import Counter
from functools import cache
from itertools import product

from .collect import encode
from .data import complete, panels, pct

TYPES = ("program", "ai", "fallback", "reparsed", "uniform")
CHOICES = ("00", "10", "01", "11")
RELATIONS = ("both_tie", "program_only", "ai_only", "same", "oppose")


def winner(grade):
    if len(grade) != 2 or set(grade) - {"0", "1"}:
        raise ValueError("Expected a pair of binary grades")
    return int(grade[0]) - int(grade[1])


def relation(a, b):
    u = winner(a)
    v = winner(b)
    if not (u or v):
        return "both_tie"
    if not v:
        return "program_only"
    if not u:
        return "ai_only"
    if u == v:
        return "same"
    return "oppose"


def joint(grades):
    m, j, r = grades
    return {
        "program": m,
        "ai": j,
        "fallback": "".join(max(a, b) for a, b in zip(m, j, strict=True)),
        "reparsed": r,
        "uniform": "0" * len(m),
    }


@cache
def choose(bits):
    """Uniform random tie-breaking among candidates with maximal binary grade."""
    if not bits or set(bits) - {"0", "1"}:
        raise ValueError("Missing label")
    maximum = max(bits)
    n = bits.count(maximum)
    return tuple(float(x == maximum) / n for x in bits)


def table_pair(sample, first, second):
    t = Counter()
    for g, n in sample.items():
        rules = joint(g)
        x, y = rules[first], rules[second]
        t["single"] += n * sum(p != q for p, q in zip(x, y, strict=True))
        t[relation(x, y)] += n
        t["rows"] += n
    return t


def distances(sample):
    raw = Counter()
    total = sum(sample.values())
    for key, count in sample.items():
        m, j, _ = key
        choices = {k: choose(v) for k, v in joint(key).items()}
        for name, vals in choices.items():
            for x, y, p in zip(m, j, vals, strict=True):
                raw[name, x + y] += count * p
        for a, b in (
            ("program", "ai"),
            ("program", "fallback"),
            ("ai", "fallback"),
            ("program", "reparsed"),
            ("reparsed", "ai"),
            ("program", "uniform"),
        ):
            tv = sum(abs(x - y) for x, y in zip(choices[a], choices[b], strict=True)) / 2
            raw[a, b, "tv"] += count * tv
    freq = {n: {h: raw[n, h] / total for h in CHOICES} for n in TYPES}
    for f in freq.values():
        if abs(sum(f.values()) - 1) > 1e-9:
            raise ValueError("Wrong selected mass")
    contrasts = {}
    for (a, b, _), v in [(k, x) for k, x in raw.items() if len(k) == 3]:
        full = v / total
        observed = sum(abs(freq[a][k] - freq[b][k]) for k in CHOICES) / 2
        if observed > full + 1e-10:
            raise ValueError("Coarsening cannot improve discrimination")
        if b == "fallback":
            # Added approvals identify all the mass moved by a nested best-answer rule.
            event = "01" if a == "program" else "10"
            if abs(observed - full) > 1e-9 or abs(freq[b][event] - freq[a][event] - full) > 1e-9:
                raise ValueError("Nested credit identity failed")
        contrasts[a, b] = (full, observed)
    return freq, contrasts


def missing_bounds(raw):
    # Retain all known entries, enumerating every completion of unobserved grades per row.
    sums = Counter()
    n = sum(raw.values())
    for (m, j, _), mass in raw.items():
        support = tuple(product(*[("0", "1") if ch == "x" else (ch,) for ch in m + j]))
        choices = Counter()
        for i, seq in enumerate(support):
            u, v = "".join(seq[:2]), "".join(seq[2:])
            h = "".join(max(a, b) for a, b in zip(u, v, strict=True))
            choices["vote_change", i] = float(winner(u) != winner(v))
            choices["opposite", i] = float(winner(u) * winner(v) < 0)
            choices["disagreement", i] = sum(a != b for a, b in zip(u, v, strict=True)) / 2
            choices["ai_tv", i] = abs(winner(u) - winner(v)) / 2
            choices["fallback_tv", i] = abs(winner(u) - winner(h)) / 2
        for k in ("opposite", "vote_change", "disagreement", "ai_tv", "fallback_tv"):
            all_values = [choices[k, i] for i in range(len(support))]
            sums[k, "low"] += mass * min(all_values)
            sums[k, "high"] += mass * max(all_values)
    return [
        (k, n, pct(sums[k, "low"] / n), pct(sums[k, "high"] / n))
        for k in sorted({x[0] for x in sums})
    ]


def by_grade(sample):
    counts = Counter()
    for (m, j, _), n in sample.items():
        x, y = sorted(a + b for a, b in zip(m, j, strict=True))
        counts[x, y] += n
    return counts


def reports():
    rows = []
    choices = []
    dist = []
    strata = []
    matrix = []
    summary = []
    for tag, raw in sorted(panels().items()):
        sample = complete(raw)
        if not sample:
            continue
        n = sum(sample.values())
        rates, contrasts = distances(sample)
        for rule, u in rates.items():
            choices.append((tag, rule, n, *(pct(u[k]) for k in CHOICES)))
        for (a, b), (tv, obs) in contrasts.items():
            dist.append(
                (
                    tag,
                    a,
                    b,
                    n,
                    pct(tv),
                    pct(0.5 + 0.5 * tv),
                    pct(0.5 + 0.5 * obs),
                    pct(0.5 + 0.25 * tv),
                )
            )
        if any(len(k[0]) != 2 for k in sample):
            continue
        for (x, y), w in sorted(by_grade(sample).items()):
            strata.append((tag, x, y, w, pct(w / n)))
        if tag == "two":
            for first, second in product(sorted(CHOICES), repeat=2):
                w = sum(v for (m, j, _), v in sample.items() if m == first and j == second)
                matrix.append((first, second, relation(first, second), w))
        for a, b in (
            ("program", "ai"),
            ("program", "fallback"),
            ("reparsed", "ai"),
            ("program", "reparsed"),
            ("ai", "fallback"),
        ):
            t = table_pair(sample, a, b)
            change = t["program_only"] + t["ai_only"] + t["oppose"]
            strict = t["same"] + t["oppose"]
            rows.append(
                (
                    tag,
                    a,
                    b,
                    n,
                    t["single"],
                    *(t[k] for k in RELATIONS),
                    change,
                    pct(t["single"] / (2 * n)),
                    pct(change / n),
                    pct(t["oppose"] / n),
                    pct(t["oppose"] / strict) if strict else "",
                )
            )
            if tag.startswith("source/"):
                summary.append(
                    (a, b, t["single"] / (2 * n), change / n, t["oppose"] / n, contrasts[a, b][0])
                )
    macro = []
    for a, b in sorted({st[:2] for st in summary}):
        values = [z[2:] for z in summary if z[:2] == (a, b)]
        macro.append(
            (a, b, len(values), *(pct(sum(v) / len(v)) for v in zip(*values, strict=True)))
        )
    return {
        "pairs.csv": encode(
            (
                "panel",
                "first",
                "second",
                "pairs",
                "disagreeing_replies",
                "both_tie",
                "first_only",
                "second_only",
                "same",
                "opposite",
                "change",
                "reply_pct",
                "change_pct",
                "opposite_pct",
                "conditional_opposite_pct",
            ),
            rows,
        ),
        "order.csv": encode(("program", "ai", "outcome", "pairs"), matrix),
        "macro.csv": encode(
            ("first", "second", "sources", "disagree_pct", "change_pct", "opposite_pct", "tv_pct"),
            macro,
        ),
        "strata.csv": encode(("panel", "left", "right", "pairs", "pct"), strata),
        "sampling.csv": encode(
            ("panel", "rule", "rows", "neither", "program_only", "ai_only", "both"), choices
        ),
        "separation.csv": encode(
            (
                "panel",
                "first",
                "second",
                "rows",
                "tv_pct",
                "index_accuracy",
                "grades_accuracy",
                "half_index_accuracy",
            ),
            dist,
        ),
        "missing.csv": encode(
            ("target", "rows", "min_pct", "max_pct"), missing_bounds(panels()["two"])
        ),
    }
