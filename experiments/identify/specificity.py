"""Which aspects of teacher feedback survive a harder set of alternatives?"""

import itertools

import numpy as np

from . import design as d
from .predict import TOL, classify, features, name, outside, squared

UNIT, ADAPT = d.PANEL["weight"].values()
FIXED = ("ctl_fix21q_s42", "ctl_fixcal_s42")
MOVES = {
    "broader": ({"unit": UNIT, "unequal": ADAPT}, {"unit": UNIT, "unequal": ADAPT + FIXED}),
    "learn_fixed": {"unit": UNIT, "unequal": ADAPT + FIXED},
    "three": {"unit": UNIT, "fixed": FIXED, "adaptive": ADAPT},
    "direct": {"fixed": FIXED, "adaptive": ADAPT},
    "seed42": {"fixed": FIXED, "adaptive": ADAPT[:1]},
}


def interval(a):
    lo, hi = np.quantile(a[1:], [0.025, 0.975], method="inverted_cdf")
    return dict(estimate=float(a[0]), low=float(lo), high=float(hi))


def matched(x, cap):
    for key, choice in MOVES.items():
        train, tests = choice if isinstance(choice, tuple) else (choice, choice)
        classes = list(tests)
        counts = {t: [] for t in classes}
        for size in d.SIZES:
            centers = outside(x, size, train)
            for lab, roles in tests.items():
                for role in roles:
                    ix, _ = classify(x[size, role], centers)
                    counts[lab].append(ix == classes.index(lab))
        hits = np.stack([np.sum(v, axis=0) for v in counts.values()])
        totals = np.array([len(v) for v in counts.values()])
        avg = 100 * (hits / totals[:, None]).mean(axis=0)
        yield dict(
            cap=cap,
            task=key,
            classes="+".join(classes),
            n="+".join(map(str, totals)),
            hits="+".join(map(str, hits[:, 0])),
            **interval(avg),
        )


def decomposition(x, cap):
    for size in d.SIZES[:2]:
        a, b = outside(x, size, d.PANEL["weight"]).swapaxes(0, 1)
        scale = squared(a, b)
        if (scale <= TOL).any():
            raise ValueError("Insufficient separation")

        def value(role, size=size, a=a, b=b, scale=scale):
            v = x[size, role]
            return (squared(v, a) - squared(v, b)) / scale

        base, up, down, both = [
            value(k) for k in ["s_route", "ctl_fixmath_s42", "ctl_fixif_s42", FIXED[0]]
        ]
        terms = {
            "unit": base,
            "math": up,
            "instruction": down,
            "both": both,
            "math_contribution": (up - base + both - down) / 2,
            "instruction_contribution": (down - base + both - up) / 2,
            "interaction": both - up - down + base,
        }
        for term, val in terms.items():
            yield dict(size=size, cap=cap, term=term, **interval(val))


def expanded(data, names):
    all_roles = (*UNIT, *ADAPT, *FIXED, "ctl_fixmath_s42", "ctl_fixif_s42", *d.TEACHERS)
    high = features(data, names, all_roles, "change", True)
    low = features(data, names, all_roles, "short_both", True)
    both = {k: np.concatenate([v, low[k]], axis=1) for k, v in high.items()}
    menu = []
    breakdown = []
    direct = []
    for cap, x in (("16k", high), ("8k", low), ("both", both)):
        menu.extend(matched(x, cap))
        breakdown.extend(decomposition(x, cap))
        if cap != "both":
            for s in d.SIZES:
                for j, k in enumerate(d.TEACHERS):
                    delta = x[s, k].reshape(-1, 3, 2).mean(axis=2)
                    idx = np.argmax(delta, axis=1)
                    tie = ((delta.max(axis=1)[:, None] - delta) <= TOL).sum(axis=1) > 1
                    idx[tie] = -1
                    direct.append(
                        dict(
                            size=s,
                            cap=cap,
                            teacher=d.DOMAINS[j],
                            predicted=name(d.DOMAINS, idx[0]),
                            bootstrap_correct=float(np.mean(idx[1:] == j)),
                            **{dom: float(delta[0, i]) for i, dom in enumerate(d.DOMAINS)},
                        )
                    )
    return menu, breakdown, direct


def permutation_reference(data, names):
    """Permute recipe names together with their seeds. Never permute evaluation items."""
    for task, choices in d.PANEL.items():
        roles = list(itertools.chain.from_iterable(choices.values()))
        x = features(data[:1], names, roles, "change", False)
        v = np.array([[[x[s, k][0] for k in group] for group in choices.values()] for s in d.SIZES])
        nlabels = len(choices)
        assignments = list(itertools.permutations(range(nlabels)))
        totals = []
        for keys in itertools.product(assignments, repeat=3):
            p = np.stack([v[i, list(perm)] for i, perm in enumerate(keys)])
            n = 0
            for i in range(3):
                proto = np.delete(p, i, axis=0).mean(axis=(0, 2))
                ix, _ = classify(p[i], proto)
                n += int(np.sum(ix == np.arange(nlabels)[:, None]))
            totals.append(n)
        yield dict(
            task=task,
            observed=totals[0],
            at_least=sum(t >= totals[0] for t in totals),
            permutations=len(totals),
            min_correct=min(totals),
            max_correct=max(totals),
        )


def scaled_jump(trajectory, template):
    """Unitless projection, zero for no change and one for a perfect match."""
    norm = np.square(template).sum(axis=-1)
    if (norm <= TOL).any():
        raise ValueError("Degenerate transition template")
    return (trajectory * template).sum(axis=-1) / norm


def transitions(data, names):
    """No base checkpoint inputs here. Each example consists of two observed endpoints."""
    rows = []

    def delta(s, source, dest, i=0, j=0):
        return (
            data[:, names.index(d.model(s, dest)), j, 0]
            - data[:, names.index(d.model(s, source)), i, 0]
        )

    for size in d.SIZES:
        template = np.mean(
            [
                delta(s, u, a)
                for s in d.SIZES
                if s != size
                for u, a in zip(UNIT, ADAPT, strict=True)
            ],
            axis=0,
        )

        def score(group, source, dest, i=0, j=0, *, size=size, template=template):
            t = delta(size, source, dest, i, j)
            z = scaled_jump(t, template)
            stand = np.linalg.norm(t, axis=-1)
            rows.append(
                dict(
                    size=size,
                    contrast=group,
                    source=source,
                    target=dest,
                    cap0=d.CAPS[i],
                    cap1=d.CAPS[j],
                    rms_pp=float(stand[0] / np.sqrt(6)),
                    called=int(z[0] > 0.5 + TOL),
                    bootstrap_call=float((z[1:] > 0.5 + TOL).mean()),
                    **interval(z),
                )
            )

        for u, a in zip(UNIT, ADAPT, strict=True):
            score("true", u, a)
        for x in FIXED:
            score("fixed", UNIT[0], x)
        for kind, roles in (("unit", UNIT), ("adaptive", ADAPT)):
            for x, y in itertools.permutations(roles, 2):
                score("reseed_" + kind, x, y)
            for r in roles:
                score("more_tokens_" + kind, r, r, 1, 0)
                score("fewer_tokens_" + kind, r, r, 0, 1)
            score("continue_" + kind, roles[0], roles[0] + "160")
        score("repeat", UNIT[0], "ctl_observe_s42")
    return rows
