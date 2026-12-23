"""Identify which domains supplied training, including when several did."""

from itertools import combinations, product

import numpy as np

from . import design as d
from . import gains, transfer
from .published import SCORES

TASKS = ("math", "code", "puzzle")
TESTS = ("MATH500", "CountDown", "AIME24", "HumanEval", "MBPP", "KK", "Zebra")
ABBR = {"M": 0, "C": 1, "P": 2}
RULES = ("direction", "two_positive", "all_positive", "largest")
HUA = ("math", "code", "science", "instruction", "tool", "general")
MA = ("math", "instruction", "swe")
MAPPINGS = {
    "sun": d.DOMAINS,
    "wang": transfer.ALL,
    "wu4": transfer.ALL,
    "wu8": transfer.ALL,
    "ma": MA,
    "hua4": HUA,
    "hua8": HUA,
    "hua30": HUA,
}
ORACLES = {"ma_rl", *(f"hua{s}_{t}" for s, t in product((4, 8, 30), ("rl", "opd")))}


def candidates(k, unrestricted=False):
    sizes = range(1, k + 1) if unrestricted else (1, k)
    return [q for n in sizes for q in combinations(range(k), n)]


def best(values):
    top, gap = d.top(values)
    return np.where(values.max(axis=-1) > d.EPS, top, -1), gap


def project(z, vectors):
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms < d.EPS) or not np.isfinite(z).all() or not np.isfinite(vectors).all():
        raise ValueError("Zero or missing direction")
    return best(z @ (vectors.T / norms))


def breadth(z):
    """0,...,D-1 are individual domains, D means all, -1 is unresolved."""
    size = z.shape[-1]
    axes = np.vstack((np.eye(size), np.ones(size)))
    order, gap = project(z, axes)
    top = best(z)[0]
    count = (z > d.EPS).sum(axis=-1)
    return {
        "direction": order,
        "two_positive": np.where(count >= 2, size, top),
        "all_positive": np.where(count == size, size, top),
        "largest": top,
    }, gap


def name(j, labels):
    return d.label(int(j), (*labels, "all"))


def assess(group, key, role, truth, z, labels, kind):
    codes, gap = breadth(z)
    return dict(
        study=group,
        group=key,
        role=role,
        kind=kind,
        truth=truth,
        changes=" ".join(f"{x:.6f}" for x in z),
        margin=float(gap),
        **{k: name(v, labels) for k, v in codes.items()},
    )


def broad_rows():
    for condition, v in SCORES.items():
        study = condition.split("_")[0]
        labels = MAPPINGS[study]
        for i, t in enumerate(labels):
            z = (np.array(v[i + 1]) - v[0]) / 1000
            yield assess(study, condition, t, t, z, labels, "single")
    for key, v in gains.BROAD.items():
        if key in ORACLES:
            continue
        study, role = key.split("_", 1)
        kind = (
            "merge"
            if role.startswith("merge_")
            or role in {"mean", "arithmetic", "sce", "ties", "ties_dare", "arithmetic_dare"}
            else "combined"
        )
        yield assess(study, study, role, "all", np.array(v) / 1000, MAPPINGS[study], kind)


def li_profiles(cap, observed):
    z = observed - observed[..., :1, :]
    for s, size in enumerate(d.SIZES):
        for j, role in enumerate(d.NAMES[1:], 1):
            truth = d.DOMAINS[(j - 1) % 3] if j < 7 else "all"
            kind = "single" if j < 7 else ("merge" if j >= 11 else "combined")
            yield assess("li" + str(cap), size, role, truth, z[s, j], d.DOMAINS, kind)


def li_resamples(cap, profiles):
    x = profiles - profiles[..., :1, :]
    for test, col, labels in [
        ("expert", slice(1, 4), np.arange(3)),
        ("student", slice(4, 7), np.arange(3)),
        ("combined", slice(7, 11), np.full(4, 3)),
        ("merge", slice(11, 13), np.full(2, 3)),
    ]:
        for method, calls in breadth(x[..., col, :])[0].items():
            correct = calls == labels
            width = (calls >= 0) & ((calls == 3) == (labels == 3))
            for outcome, flags in (("exact", correct), ("breadth", width)):
                yield dict(
                    cap=cap,
                    test=test,
                    rule=method,
                    outcome=outcome,
                    n=flags[0].size,
                    **d.interval(flags.sum(axis=(1, 2))),
                )


def cap_only():
    names, blocks = d.records.read_grades(d.src.RESULTS / d.records.RAW)
    per = []
    for k, (_, m) in d.src.SUITES.items():
        scores = blocks[k][:, :, 0, :].mean(axis=0) * 100 / m
        per.append(scores[0] - scores[1])
    domain = np.array(per).reshape(3, 2, len(names)).mean(axis=1).T
    roster = {d.src.model(s, t) for s, t in product(d.SIZES, d.NAMES)}
    for model, z in zip(names, domain, strict=True):
        yield assess(
            "cap_only",
            "selected" if model in roster else "additional",
            model,
            "no_training",
            z,
            d.DOMAINS,
            "serving",
        )


def average(source, omit=None):
    blocks = ((0, 1, 2), (3, 4), (5, 6))
    return np.array([np.mean([source[i] for i in part if i != omit]) / 100 for part in blocks])


def as_label(ids):
    return "+".join(TASKS[i] for i in ids) if ids else "unresolved"


def decode(name, vector, reference):
    subsets = candidates(3, True)
    options = np.array([[int(i in q) for i in range(3)] for q in subsets])
    truth = tuple(sorted(ABBR[i] for i in name))

    def match(vectors):
        j, _ = project(vector, vectors)
        return subsets[int(j)] if j >= 0 else ()

    def first(k):
        t = np.argsort(-vector)
        if k < len(t) and abs(vector[t[k - 1]] - vector[t[k]]) < d.EPS:
            return ()
        return tuple(sorted(t[:k])) if vector[t[0]] > d.EPS else ()

    chosen = {
        "direction": match(options),
        "positive": tuple(np.flatnonzero(vector > d.EPS)),
        "largest": first(1),
        "known_size": first(len(truth)),
    }
    if len(truth) > 1:
        chosen["dictionary"] = match(options @ reference)
        chosen["unit_dictionary"] = match(
            options @ (reference / np.linalg.norm(reference, axis=1)[:, None])
        )
    for key, guess in chosen.items():
        yield dict(
            model=name,
            truth=as_label(truth),
            rule=key,
            predicted=as_label(guess),
            exact=int(truth == guess),
            size=int(len(guess) == len(truth)),
            overlap=len(set(truth) & set(guess)) / len(set(truth) | set(guess)),
            **dict(zip(TASKS, vector, strict=True)),
        )


def seven():
    for omit in [None, *range(7)]:
        data = {k: average(v, omit) for k, v in gains.SEVEN.items()}
        ref = np.stack([data[t] for t in "MCP"])
        for k, v in data.items():
            for item in decode(k, v, ref):
                yield dict(omitted="none" if omit is None else TESTS[omit], **item)


def controls():
    for k in ("M", "C", "P", "MCP"):
        label = "all" if len(k) == 3 else TASKS[ABBR[k]]
        yield assess(
            "yu",
            "table12",
            k,
            label,
            average(gains.SEVEN[k]),
            TASKS,
            "single" if len(k) == 1 else "combined",
        )
    for key, v in gains.ADDITIONAL.items():
        start, task = key.split("_")
        t = "math" if task in {"dsr", "countdown", "math"} else "puzzle"
        yield assess("yu_extra", start, task, t, average(v), TASKS, "single")


def summary(rows):
    for study in sorted({row["study"] for row in rows}):
        for kind in ("single", "combined", "merge"):
            selected = [r for r in rows if r["study"] == study and r["kind"] == kind]
            if not selected:
                continue
            for method in RULES:
                exact = sum(r["truth"] == r[method] for r in selected)
                right = sum(
                    r[method] != "unresolved" and (r["truth"] == "all") == (r[method] == "all")
                    for r in selected
                )
                yield dict(
                    study=study,
                    kind=kind,
                    rule=method,
                    n=len(selected),
                    exact=exact,
                    breadth=right,
                    unresolved=sum(r[method] == "unresolved" for r in selected),
                )


def distinct(rows):
    for a, b in combinations(transfer.ALL, 2):
        group = [r for r in rows if r["a"] == a and r["b"] == b]
        wu = [r for r in group if r["case"] == "both" and r["fit"].startswith("wu4")]
        between = [r for r in group if r["case"] == "wang_to_wu"]
        if len(wu) != 2 or len(between) != 4:
            raise ValueError("Missing panel pairs")
        for name, z in (("within", wu), ("external", between)):
            good = [r for r in z if r["outside_score"] > d.EPS]
            yield dict(
                a=a,
                b=b,
                case=name,
                n=len(z),
                outside=len(good),
                full=sum(r["all_score"] > d.EPS for r in z),
                ambiguous=sum(r["ambiguous"] for r in z),
                robust_hits=sum(1 - r["ambiguous"] for r in good),
            )
