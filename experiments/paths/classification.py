"""Individual, balanced and permutation assignments from archived held-out scores."""

from itertools import combinations, permutations, product

import numpy as np

from experiments.alignment.data import encode

from . import crossfit as c
from . import data as d
from . import geometry as g
from . import predictors as p
from .analysis import batch_scores
from .statistics import interval, number, numbers, resample

DIRECT = tuple(t for t in (*p.OWN, *p.FOREIGN, p.TRANSFER[0]) if t.model != "same")
FAMILY = sum(len(t.names) for t in DIRECT)
THRESHOLD = 120
FOUR = ("mean", "sum", "label80", "norm80")
SUMMARY = (
    "question split group reference centering labels scope calls hits accuracy "
    "units correct assignment_credit predicted balanced"
)
TARGETS = "model panel group label expected n family gap low high decision"
RELEASE = "panel scope label n hits accuracy low high to_47 to_48 to_5 to_55"
ONE = (
    "panel score n mean threshold evidence_two evidence_three lower lower_exception_two "
    "lower_exception_three batches batch_lower"
)


def vote(x):
    """No label-order advantage at exact ties."""
    good = x == x.max(-1, keepdims=True)
    return good / good.sum(-1, keepdims=True)


def pair(x):
    return x.reshape(*x.shape[:-1], 2, 2).sum(-1)


def names(choices):
    return "|".join("".join(str(j) for j in np.flatnonzero(row)) for row in choices)


def assign(total):
    """One copy of each label, fractional credit over all optimal assignments."""
    n = len(total)
    options = np.array(list(permutations(range(n))))
    score = total[np.arange(n), options].sum(-1)
    best = options[score == score.max()]
    return float(np.sum(best == np.arange(n)) / len(best)), names(np.eye(n)[best].sum(0))


def assess(lead, values, scope):
    k = values.shape[-1]
    if values.shape[-3] != k:
        raise ValueError("Balanced groups only")
    scores = vote(values)
    calls = int(scores.size / k)
    correct = np.take_along_axis(
        scores, np.arange(k)[None, None, None, :, None, None], axis=-1
    ).sum()
    total = values.sum(
        axis=tuple(j for j in range(values.ndim) if j not in (values.ndim - 3, values.ndim - 1))
    )
    chosen = vote(total)
    credit, assignment = assign(total)
    return (
        *lead,
        k,
        scope,
        calls,
        *numbers((correct, correct / calls)),
        k,
        *numbers((np.trace(chosen), credit)),
        names(chosen),
        assignment,
    )


def balanced(lead, scopes, binary=False):
    for scope, part in scopes:
        yield assess(lead, part, scope)
        if binary:
            # Classes 0 and 1 share the merge label. Compare the binary prediction
            # of each model separately. The one-each constraint becomes two of each.
            val = pair(part)
            total = val.sum((0, 1, 2, 4))
            if len(total) != 4:
                raise ValueError("Four recipes required")
            calls = val.size // 2
            truth = np.array([0, 0, 1, 1])
            credit = vote(val)
            right = np.take_along_axis(
                credit, truth[None, None, None, :, None, None], axis=-1
            ).sum()
            choice = vote(total)
            perms = np.unique(np.array(list(permutations(truth))), axis=0)
            score = total[np.arange(4), perms].sum(-1)
            best = perms[score == score.max()]
            frac = float((best == truth).sum() / len(best))
            yield (
                *lead,
                2,
                scope,
                calls,
                *numbers((right, right / calls)),
                4,
                *numbers((choice[np.arange(4), truth].sum(), frac)),
                names(choice),
                names(np.eye(2)[best].sum(0)),
            )


def scopes(x, folds=False):
    yield "all", x
    if folds:
        for i in (0, 1):
            yield "fold" + str(i), x[c.folds() == i]
    for i, task in enumerate(d.TASKS):
        yield task, x[:, i : i + 1]


def matched(folder):
    for (target, setting, group), x in c.read(folder):
        groups = c.DESIGNS[target][0]
        j = groups.index(group)
        refs = [("same", x[..., j, :])]
        if len(groups) > 1:
            refs.append(("other", np.delete(x, j, axis=-2).sum(-2)))
            refs.extend((name, x[..., i, :]) for i, name in enumerate(groups) if i != j)
        for ref, z in refs:
            lead = (target, setting, group, ref)
            if target == "recipe":
                for kind, y in (
                    ("raw", z[:, :, :, :4]),
                    ("parent", z[:, :, :, :4] - z[:, :, :, 4:5]),
                ):
                    yield from balanced((*lead, kind), scopes(y, True), True)
            else:
                yield from balanced((*lead, "raw"), scopes(z, True))


def repeats(pred):
    for t in p.OWN:
        x = pred[t][:, :, :, [t.names.index(v) for v in FOUR]]
        lead = ("recipe", "repeat", t.group, t.model, "raw")
        yield from balanced(lead, scopes(x), True)
    for t in p.RELEASE:
        x = pred[t]
        lead = ("release", t.panel, "opus", "other_panel", "raw")
        yield from balanced(lead, scopes(x))


def binary_cases(pred):
    for t in (*p.OWN, *p.FOREIGN, *p.TRANSFER):
        x = pair(pred[t])
        gap = (x[..., 1] - x[..., 0]).mean((1, 2, 4)) / 1e8
        low = interval(resample(gap), FAMILY)
        for i, key in enumerate(t.names):
            truth = "outside"
            if key in ("mean", "sum", "merge"):
                truth = "merge"
            elif key in ("mopd", "label80", "label160", "norm80", "norm160"):
                truth = "student"
            elif t.group == "opus":
                truth = "unknown"
            v, a, b = (col[i] for col in low)
            label = "student" if a > 0 else "merge" if b < 0 else "abstain"
            yield (*t.lead, key, truth, len(gap), FAMILY, *numbers((v, a, b)), label)


def release_rows(pred):
    for test in p.RELEASE:
        x = vote(pred[test])
        parts = [("all", x), ("first", x[..., 0:1, :]), ("second", x[..., 1:2, :])]
        parts.extend((key, x[:, j : j + 1]) for j, key in enumerate(d.TASKS))
        for scope, z in parts:
            counts = z.sum((0, 1, 2, 4))
            n = int(counts.sum() / 4)
            per = z.mean((1, 2, 4))
            val = np.diagonal(per, axis1=1, axis2=2)
            bounds = interval(resample(np.column_stack([val, val.mean(-1)])))
            for j, key in enumerate((*p.RECENT, "all")):
                line = counts[j] if j < 4 else counts.sum(0)
                hits = counts[j, j] if j < 4 else np.trace(counts)
                yield (
                    test.panel,
                    scope,
                    key,
                    n if j < 4 else 4 * n,
                    number(hits),
                    *numbers(x[j] for x in bounds),
                    *numbers(line),
                )


def orientations(predictions, k):
    """Only one prediction per label. The other call is averaged over, never compared."""
    if predictions.shape[-3:] != (4, 2, 4) or k not in (3, 4):
        raise ValueError("Expected two predictions from each of four services")
    signs = []
    bits = np.array(list(product((0, 1), repeat=k)))
    for which in combinations(range(4), k):
        entries = predictions[..., np.array(which), bits, :][..., list(which)]
        contrast = entries[..., :-1] - entries[..., [-1]]
        pts = np.concatenate((contrast / 1e8, np.ones_like(entries[..., [-1]])), axis=-1)
        z = g.canonical_det(pts)
        signs.append(np.where(abs(z) > 1e-10, np.sign(z), 0).mean(-1))
    return np.mean(signs, axis=0)


def accuracy_e(x, b):
    if not 0 < b <= 1 or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Not a rate")
    return np.mean(np.prod(1 + (x[:, None] - b) / b * (np.arange(1, 11) / 10), axis=0))


def accuracy_lower(x, threshold=THRESHOLD):
    if not 0 <= np.min(x) <= np.max(x) <= 1 or threshold <= 1:
        raise ValueError("Invalid threshold or score")
    if x.max() == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    # At extremely small proposed means, product overflow can be avoided by logs.
    for _ in range(48):
        b = (lo + hi) / 2
        bets = np.arange(1, 11) / 10
        terms = (1 - bets) + x[:, None] * bets / b
        with np.errstate(divide="ignore"):
            passed = np.logaddexp.reduce(np.log(terms).sum(0)) >= np.log(10 * threshold)
        if passed:
            lo = b
        else:
            hi = b
    return lo


def evidence(pred):
    for t in p.RELEASE:
        z = pred[t]
        y = vote(z).mean((1, 2, 4))
        a = np.diagonal(y, axis1=-1, axis2=-2).mean(-1)
        b = batch_scores(a, t.panel)
        low = accuracy_lower(a)
        yield (
            t.panel,
            "accuracy",
            len(a),
            number(a.mean()),
            THRESHOLD,
            f"{accuracy_e(a, 0.5):.10e}",
            f"{accuracy_e(a, 0.75):.10e}",
            *numbers((low, max(0, low - 0.5), max(0, low - 0.75))),
            len(b),
            number(accuracy_lower(b)),
        )
        for k in (3, 4):
            v = orientations(z, k).mean((1, 2))
            q = batch_scores(v, t.panel)
            cut = g.lower_limit(v, THRESHOLD)
            e = f"{g.evalue(v):.10e}"
            yield (
                t.panel,
                "sign" + str(k),
                len(v),
                number(v.mean()),
                THRESHOLD,
                e if k == 3 else "",
                e if k == 4 else "",
                number(cut),
                number(cut / k) if k == 3 else "",
                number(cut / k) if k == 4 else "",
                len(q),
                number(g.lower_limit(q, THRESHOLD)),
            )


def tables(folder=d.OUT):
    pred = p.read(folder)
    return {
        "classification.csv": encode(SUMMARY.split(), (*repeats(pred), *matched(folder))),
        "choices.csv": encode(TARGETS.split(), binary_cases(pred)),
        "releases.csv": encode(RELEASE.split(), release_rows(pred)),
        "single.csv": encode(ONE.split(), evidence(pred)),
    }
