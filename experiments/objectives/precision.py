"""Display precision and gain cutoffs. These ranges omit sampling variation."""

import numpy as np

from . import breadth, gains


def mixture_check():
    # Each domain mean uses two-decimal percentage inputs. Allow every
    # gain (outcome minus parent) to change independently by 0.01 point.
    # This deliberately ignores cancellation of a shared parent.
    choices = breadth.candidates(3, True)
    vectors = np.array([[int(i in s) for i in range(3)] for s in choices])
    units = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    for omit in [None, *range(7)]:
        table = {k: breadth.average(v, omit) for k, v in gains.SEVEN.items()}
        ref = np.array([table[t][i] for i, t in enumerate("MCP")])
        for key, v in table.items():
            scores = units @ v
            i = np.argmax(scores)
            parts = [units[i] - u for j, u in enumerate(units) if j != i] + [units[i]]
            margin = min(v @ x - 0.01 * abs(x).sum() for x in parts)
            mid = min(abs(v - ref * 0.5)) - 0.015
            yield dict(
                omitted="none" if omit is None else breadth.TESTS[omit],
                model=key,
                group="mixture" if len(key) > 1 else "fit",
                raw_worst_margin=float(margin),
                midpoint_worst_margin=float(mid),
                raw_stable=int(margin > 0),
                midpoint_stable=int(mid > 0 and min(ref) > 0.01),
            )


def thresholds(rows):
    active = [r for r in rows if r["omit"] == "none" and r["case"] in ("additional", "same_domain")]
    pos = [r["largest"] for r in active if r["case"] == "additional"]
    neg = [
        r["largest"]
        for r in active
        if r["case"] == "same_domain" and r["predicted"] != "unresolved"
    ]
    for threshold in sorted({0, *pos, *neg}):
        yield dict(
            minimum=threshold,
            accepted=sum(v >= threshold for v in pos),
            false_count=sum(v >= threshold for v in neg),
            all_true_no_false=int(min(pos) >= threshold > max(neg)),
            lowest_positive=min(pos),
            highest_control=max(neg),
        )
