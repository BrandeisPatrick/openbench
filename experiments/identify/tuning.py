"""Is the prediction useful for a later benchmark or a choice among tuning runs?"""

import numpy as np

from . import design as d
from .predict import TOL, classify, features, name, outside


def winner(scores):
    return np.flatnonzero(scores >= np.max(scores) - TOL)


def alternatives(names, data):
    return features(data, names, d.MENU, "change", True)


def forecast(x, key, target):
    classes = {t: (t,) for t in d.MENU}
    for size in d.SIZES:
        centers = outside(x, size, classes)[0]
        for j, t in enumerate(d.MENU):
            observed = x[size, t][0, key]
            idx, _ = classify(observed, centers[:, key])
            selected = centers[idx, target] if idx >= 0 else centers[:, target].mean(axis=0)
            for k, domain in enumerate(d.DOMAINS):
                y = x[size, t][0, target[k]]
                choices = {
                    "inferred": selected[k],
                    "unchanged": 0.0,
                    "carry": observed[k],
                    "pooled": centers[:, target[k]].mean(),
                    "known": centers[j, target[k]],
                }
                for method, value in choices.items():
                    yield dict(
                        size=size,
                        model=t,
                        predicted=name(d.MENU, idx),
                        domain=domain,
                        method=method,
                        observed=float(observed[k]),
                        forecast=float(value),
                        actual=float(y),
                        error=float(abs(y - value)),
                    )


def select(x, key, target):
    source = np.array([x["2B", t][0, key] for t in d.MENU])
    common = winner(source.mean(axis=1))
    for size in ("4B", "9B"):
        for k, domain in enumerate(d.DOMAINS):
            actual = np.array([x[size, t][0, target[k]] for t in d.MENU])
            decision = {
                "small": winner(source[:, k]),
                "specialist": [d.MENU.index(d.TEACHERS[k])],
                "general": common,
                "uniform": np.arange(len(d.MENU)),
                "hindsight": winner(actual),
            }
            for policy, ix in decision.items():
                gain = actual[ix].mean()
                yield dict(
                    size=size,
                    domain=domain,
                    policy=policy,
                    choice="+".join(d.MENU[j] for j in ix),
                    gain=float(gain),
                    regret=float(actual.max() - gain),
                )


def evaluate(names, data):
    x = alternatives(names, data[:1])
    f = []
    s = []
    stats = []
    for way, left in [("forward", 0), ("reverse", 1)]:
        key = np.arange(left, 6, 2)
        target = np.arange(1 - left, 6, 2)
        ff = list(forecast(x, key, target))
        ss = list(select(x, key, target))
        f.extend(dict(direction=way, **v) for v in ff)
        s.extend(dict(direction=way, **v) for v in ss)
        for method in ("inferred", "unchanged", "carry", "pooled", "known"):
            rows = [v for v in ff if v["method"] == method]
            n = sum(v["model"] == v["predicted"] for v in rows if v["domain"] == "math")
            stats.append(
                dict(
                    direction=way,
                    task="forecast",
                    method=method,
                    n=len(rows),
                    correct_of_21=n if method == "inferred" else None,
                    mae=float(np.mean([v["error"] for v in rows])),
                    gain=None,
                    regret=None,
                )
            )
        for policy in ("small", "specialist", "general", "uniform", "hindsight"):
            rows = [v for v in ss if v["policy"] == policy]
            stats.append(
                dict(
                    direction=way,
                    task="selection",
                    method=policy,
                    n=len(rows),
                    correct_of_21=None,
                    mae=None,
                    gain=float(np.mean([v["gain"] for v in rows])),
                    regret=float(np.mean([v["regret"] for v in rows])),
                )
            )
    return f, s, stats
