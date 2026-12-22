"""Stopping-rate diagnostics on the controlled grades and earlier science problems."""

import csv
import itertools

import numpy as np

from experiments.transfer import items
from experiments.weighting.data import digest

from . import design as d
from . import predict
from .companions import PRIMARY
from .specificity import ADAPT, UNIT, interval

PLAN = "6974bf3f1f730dda63c6d9df1f9cd95725873f92"
PLAN_HASH = "bf7a77c1b610cc3181bddc55f6160e0e042d073f60649eac65bf00f60a752f55"
HASH = "a93d4d8380875b699b0ca3ffb8a0f8aad698c6f53c3b385250cb8cca682e7689"
TESTS = {"joint": ("mix", ("q4", "q8", "q9")), "merge": ("merge", ("q4", "q8", "sm"))}
SIGNALS = ("timeout2048", "timeout1024", "log_length", "accuracy")


def stopping(names, data):
    def level(size, role, idx):
        if role == "none":
            return 0.0
        return data[:, names.index(d.model(size, role)), idx, 1]

    for fit, use, reference in itertools.product(range(2), range(2), ("none", "base", PRIMARY)):
        same = []
        changed = []
        for left, right in itertools.combinations(d.SIZES, 2):
            (source,) = set(d.SIZES) - {left, right}
            t = np.mean(
                [
                    level(source, a, fit) - level(source, u, fit)
                    for u, a in zip(UNIT, ADAPT, strict=True)
                ],
                axis=0,
            )
            baseline = level(right, reference, use) - level(left, reference, use)
            templates = np.stack([-t, np.zeros_like(t), t], axis=1)
            for i, j, k in itertools.product(range(2), range(2), range(3)):
                a = level(left, (UNIT, ADAPT)[i][k], use)
                b = level(right, (UNIT, ADAPT)[j][k], use)
                pred, _ = predict.classify(b - a - baseline, templates)
                (same if i == j else changed).append(pred - 1 == j - i)
        yield dict(
            train=d.CAPS[fit],
            test=d.CAPS[use],
            reference=reference,
            no_alarm=int(np.sum(same, axis=0)[0]),
            direction=int(np.sum(changed, axis=0)[0]),
            n=len(same + changed),
            **interval(np.sum(same + changed, axis=0)),
        )


def science_inputs(boot=d.BOOT):
    p = items.ROOT / "results/counts.csv"
    if digest(p) != HASH:
        raise ValueError("Unexpected science counts")
    wanted = {
        s + "_" + role
        for other, groups in TESTS.values()
        for s in groups
        for role in ("mopd", "parent", other)
    }
    cells = {}
    topics = {}
    with p.open() as f:
        for r in csv.DictReader(f):
            if r["domain"] == "pilot" or r["model"] not in wanted:
                continue
            key = r["model"], r["id"], r["form"], int(r["limit"])
            if key in cells or r["n"] != "6":
                raise ValueError("Ambiguous science panel")
            cells[key] = r
            topics.setdefault(r["domain"], set()).add(r["id"])
    if (
        len(topics) != 10
        or any(len(x) != 15 for x in topics.values())
        or len(cells) != len(wanted) * 1200
    ):
        raise ValueError("Unexpected science inventory")
    rng = np.random.default_rng(d.SEED + 6)
    matrices = [
        np.vstack([np.ones(15), rng.multinomial(15, np.full(15, 1 / 15), size=boot)]) / 90
        for _ in range(10)
    ]
    for m in sorted(wanted):
        parts = []
        for probs, weights in zip(sorted(topics), matrices, strict=True):
            values = []
            for item, form in itertools.product(sorted(topics[probs]), items.FORMS):
                short = cells[m, item, form, 1024]
                long = cells[m, item, form, 2048]
                values.append(
                    [
                        int(long["timeout"]),
                        int(short["timeout"]),
                        int(long["tokens"]),
                        int(long["correct"]),
                    ]
                )
            block = (weights @ np.array(values).reshape(15, -1)).reshape(boot + 1, 4, 4)
            parts.append(block)
        data = np.concatenate(parts, axis=1)
        if (data[:, :, 2] <= 0).any():
            raise ValueError("Invalid token count")
        data[:, :, 2] = np.log(data[:, :, 2])
        yield m, data


def evaluate():
    inputs = dict(science_inputs())
    out = []
    stats = []
    for k, signal in enumerate(SIGNALS):
        for task, (other, groups) in TESTS.items():
            for method in ("raw", "initial"):
                hits = []
                orders = []
                ties = []
                for g in groups:
                    train = [s for s in groups if d.PROJECT[s] != d.PROJECT[g]]

                    def observed(s, mode, h=k, access=method):
                        z = inputs[s + "_" + mode][:, :, h]
                        return z if access == "raw" else z - inputs[s + "_parent"][:, :, h]

                    proto = np.stack(
                        [np.mean([observed(s, r) for s in train], axis=0) for r in ("mopd", other)],
                        axis=1,
                    )
                    a, b = observed(g, "mopd"), observed(g, other)
                    ca, _ = predict.classify(a, proto)
                    cb, _ = predict.classify(b, proto)
                    score = (
                        predict.squared(a, proto[:, 1])
                        + predict.squared(b, proto[:, 0])
                        - predict.squared(a, proto[:, 0])
                        - predict.squared(b, proto[:, 1])
                    )
                    hits.extend([ca == 0, cb == 1])
                    orders.append(score > predict.TOL)
                    ties.extend([ca < 0, cb < 0])
                    out.append(
                        dict(
                            signal=signal,
                            task=task,
                            access=method,
                            held_out=g,
                            train="+".join(train),
                            student=predict.name(["mopd", other], ca[0]),
                            alternative=predict.name(["mopd", other], cb[0]),
                            ordering=int(np.sign(score[0])) if abs(score[0]) > predict.TOL else 0,
                            margin=float(score[0]),
                        )
                    )
                for level, obs in (("exact", hits), ("order", orders), ("unresolved", ties)):
                    stats.append(
                        dict(
                            signal=signal,
                            task=task,
                            access=method,
                            measure=level,
                            n=len(obs),
                            **interval(np.sum(obs, axis=0)),
                        )
                    )
    return out, stats
