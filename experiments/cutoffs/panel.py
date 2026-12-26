"""Post-training attribution on checkpoints excluded from all three source fits."""

import csv
from collections import Counter

import numpy as np

from experiments.paths import data as d
from experiments.paths import predictors as p

from .geometry import best_mix, tail_rules, witness

SEED = 25122026
NBOOT = 20_000
NAMES = tuple(f"{t.group}.{m}" for t in p.FOREIGN for m in t.names)
ROLES = tuple(name.split(".")[1] for name in NAMES)
LABELS = tuple({"merge": -1, "mopd": 1}.get(m, 0) for m in ROLES)
PROJECTS = tuple("wu" if k.startswith("wu") else k.split(".")[0] for k in NAMES)
CONTROL = tuple(t if t in {"parent", "mix"} else "stages" for t in ROLES)
UNIT = 100_000_000


def ordered(table):
    """Match the existing 20 held-out checkpoints by both name and group."""
    selected = [r for r in table if r["model"] == "foreign" and r["panel"] == "repeat"]
    if tuple(f"{r['group']}.{r['label']}" for r in selected) != NAMES:
        raise ValueError("New held-out panel")
    if tuple(r["expected"] for r in selected) != tuple(
        {0: "outside", -1: "merge", 1: "student"}[i] for i in LABELS
    ):
        raise ValueError("Changed target definitions")
    return selected


def panel():
    predictions = p.read()
    z = np.concatenate([predictions[t] for t in p.FOREIGN], axis=3)
    if z.shape != (48, 3, 2, 20, 4, 4) or p.CLASSES != ("mean", "sum", "label80", "norm80"):
        raise ValueError("New task or class order")
    # The last dimension is the score coordinate. The others index
    # problems, tasks, wordings, checkpoints and repeated draws.
    return z, z[..., 2:].sum(-1) - z[..., :2].sum(-1)


def score(v):
    return f"{v / UNIT:.10f}"


def on_panel(x):
    with (d.OUT / "choices.csv").open() as f:
        published = ordered(csv.DictReader(f))
    means = x.mean((0, 2, 4)).T
    totals = x.sum((0, 1, 2, 4))
    ranks = totals.argsort().argsort() + 1
    for j, name in enumerate(NAMES):
        expected = published[j]
        if abs(float(expected["gap"]) - totals[j] / (1152 * UNIT)) > 5.1e-9:
            raise ValueError("Score does not match the source publication")
        yield (
            name,
            expected["expected"],
            int(ranks[j]),
            int(totals[j]),
            score(totals[j] / 1152),
            *map(score, means[j]),
            expected["low"],
            expected["high"],
            expected["decision"],
        )


def relative(x):
    z = x.sum((0, 1, 2, 4))
    for j, name in enumerate(NAMES):
        if ROLES[j] not in ("merge", "mopd", "mix"):
            continue
        parent = name.split(".")[0] + ".parent"
        v = int(z[j] - z[NAMES.index(parent)])
        yield name, parent, v, score(v / 1152)


def cuts(x):
    z = x.sum((0, 1, 2, 4))
    for direction in (1, -1):
        for row in tail_rules(direction * z, LABELS):
            yield direction, *row


def frontier(rules):
    for direction in (1, -1):
        sub = [r for r in rules if r[0] == direction]
        for target in range(8):
            options = [(r[5], r[4], r[1], r[2], r[3]) for r in sub if r[3] >= target]
            if options:
                yield direction, target, 1, *min(options)
            else:
                yield direction, target, 0, "", "", "", "", ""


def count_blockers(a, b, truth=LABELS):
    """Minimum false alarms to reach each target, with the other tail disabled.

    a is the merge decision variable and b the student variable. This also
    covers using an upper endpoint for a and a lower endpoint for b.
    """
    t = np.asarray(truth)
    controls = t == 0
    return np.stack(
        [
            (a[..., controls] <= a[..., [j]]).sum(-1)
            if label == -1
            else (b[..., controls] >= b[..., [j]]).sum(-1)
            for j, label in enumerate(truth)
            if label
        ],
        axis=-1,
    )


def block_table(x):
    s = x.sum((0, 1, 2, 4))
    with (d.OUT / "choices.csv").open() as f:
        published = ordered(csv.DictReader(f))
    low = np.array([float(r["low"]) for r in published])
    high = np.array([float(r["high"]) for r in published])
    for name, a, b in (("mean", s, s), ("interval", high, low)):
        counts = count_blockers(a, b)
        j = 0
        for i, role in enumerate(LABELS):
            if not role:
                continue
            rivals = [
                NAMES[k]
                for k, t in enumerate(LABELS)
                if not t and (a[k] <= a[i] if role < 0 else b[k] >= b[i])
            ]
            if len(rivals) != counts[j]:
                raise ValueError("Blocker counts disagree")
            yield name, NAMES[i], int(counts[j]), "|".join(rivals)
            j += 1


def contrasts(x):
    """Explicit order witnesses for arbitrary nonnegative task weights."""
    z = x.sum((0, 2, 4)).T
    for model, rivals, sign in [
        ("smol.parent", ("wu4.merge",), -1),
        ("smol.parent", ("wu8.merge",), -1),
        ("smol.parent", ("smol.merge",), -1),
        ("wu4.mix", ("wu4.mopd",), 1),
        ("ol.dpo", ("smol.mopd",), 1),
        ("ol.rlvr", ("wu8.mopd", "vl9.mopd"), 1),
    ]:
        q = len(rivals)
        delta = sign * (q * z[NAMES.index(model)] - sum(z[NAMES.index(r)] for r in rivals))
        if min(delta) <= 0:
            raise ValueError("A task ceased to satisfy the certificate")
        yield model, "|".join(rivals), sign, *map(int, delta), q, *map(score, delta / (q * 384))
    rewrite = z[:, 2]
    if (
        np.count_nonzero(rewrite == rewrite.max()) != 1
        or NAMES[int(rewrite.argmax())] != "wu8.mopd"
    ):
        raise ValueError("Rewriting is no longer a sharp example")


def hulls(z, x):
    """Use exact arithmetic to check three intersections of convex hulls."""
    four = z.sum((0, 1, 2, 4))
    six = x.sum((0, 4)).reshape(6, 20).T
    students = [n for n, y in zip(NAMES, LABELS, strict=True) if y == 1]
    merges = [n for n, y in zip(NAMES, LABELS, strict=True) if y == -1]
    for view, data, group1, group2 in (
        ("outputs", four, students[:3], merges),
        ("student", six, students, ["smol.parent", "vl9.parent", "ol.sft", "ol.rlvr"]),
        ("merge", six, merges, ["wu4.mix", "wu4.parent", "smol.parent", "tu.dpo", "ol.sft"]),
    ):
        a, b = ([data[NAMES.index(m)] for m in group] for group in (group1, group2))
        coeff = witness(a, b)
        den = sum(coeff[: len(a)])
        for j, (n, k) in enumerate(zip(group1 + group2, coeff, strict=True)):
            v = data[NAMES.index(n)].tolist()
            yield (
                view,
                n,
                int(j < len(a)),
                abs(k),
                den,
                f"{abs(k) / den:.10f}",
                *v,
                *([""] * (6 - len(v))),
            )


def variants(x):
    z = x.sum(axis=(0, 2, 4)).T
    yield "all", "all", z, LABELS
    for j in range(len(x)):
        yield "drop_problem", j, z - x[j].sum((1, 3)).T, LABELS
    for j, name in enumerate(("counts", "rates", "geometry", "records")):
        yield "drop_topic", name, z - x[j * 12 : (j + 1) * 12].sum((0, 2, 4)).T, LABELS
    for j in range(2):
        yield "wording", j, x[:, :, j].sum((0, 3)).T, LABELS
        yield "draw_half", j, x[..., j * 2 : j * 2 + 2].sum((0, 2, 4)).T, LABELS
        keep = np.arange(len(x)) % 12 // 6 == j
        yield "problem_half", j, x[keep].sum((0, 2, 4)).T, LABELS
    for subset, role, options in (
        ("drop_project", PROJECTS, sorted(set(PROJECTS))),
        ("drop_controls", CONTROL, ("parent", "mix", "stages")),
    ):
        for name in options:
            keep = [
                r != name or (subset == "drop_controls" and y != 0)
                for r, y in zip(role, LABELS, strict=True)
            ]
            yield subset, name, z[keep], tuple(t for t, k in zip(LABELS, keep, strict=True) if k)


def six_calls(x):
    """Retrospective deletion check for the best equal-weight six-target result."""
    for kind, key, z, truth in variants(x):
        if kind not in ("all", "drop_problem"):
            continue
        eligible = [r[4] for r in tail_rules(z.sum(1), truth) if r[2] >= 6]
        yield (kind, key, len(eligible), min(eligible, default=""))


def sensitivities(x):
    for kind, key, z, truth in variants(x):
        s = z.sum(1)
        counts = count_blockers(s, s, truth)
        maximum = best_mix(z, truth)
        plain = max(r[2] for r in tail_rules(s, truth) if not r[3] and not r[4])
        yield (
            kind,
            key,
            len(counts),
            truth.count(0),
            min(counts),
            plain,
            maximum,
            *(min(count_blockers(v, v, truth)) for v in z.T),
        )


def stability(x):
    """Fixed-score sensitivity to drawing whole problems within each topic."""
    rng = np.random.default_rng(SEED)
    sample = rng.integers(12, size=(NBOOT, 4, 12)) + np.arange(4)[None, :, None] * 12
    mult = np.zeros((NBOOT, 48), np.int64)
    np.add.at(mult, (np.arange(NBOOT)[:, None], sample.reshape(NBOOT, 48)), 1)
    z = (mult @ x.sum((2, 4)).reshape(48, -1)).reshape(NBOOT, 3, 20)
    s = z.sum(1)
    blockers = count_blockers(s, s).min(1)
    for name, vals in (
        ("false_to_first", blockers),
        ("code_below_zero", (z[:, 1, :] < 0).sum(1)),
        ("rewrite_above_zero", (z[:, 2, :] > 0).sum(1)),
        ("rewrite_above_code", (z[:, 2, :] > z[:, 1, :]).sum(1)),
        ("max_clean_reweighted", [best_mix(v.T, LABELS) for v in z]),
    ):
        for outcome, ct in sorted(Counter(map(int, vals)).items()):
            yield name, outcome, ct, NBOOT, f"{ct / NBOOT:.6f}"


def signed_weights(x):
    """Convex combinations that bound arbitrary signed weights on three tasks."""
    z = x.sum((0, 2, 4)).T
    # An exact equality for each singleton and for the last two students' mean.
    for targets, controls in (
        (("wu4.mopd",), ("wu4.mix", "wu8.mix", "wu8.parent", "tu.dpo")),
        (("wu4.merge",), ("wu4.mix", "wu4.parent", "wu8.mix", "tu.dpo")),
        (("smol.mopd",), ("smol.parent", "tu.dpo", "tu.rlvr", "ol.rlvr")),
        (("smol.merge",), ("vl9.parent", "tu.dpo", "tu.rlvr", "ol.sft")),
        (("wu8.mopd", "vl9.mopd"), ("wu4.parent", "vl9.parent", "tu.sft", "ol.dpo")),
    ):
        k = len(targets)
        point = sum(z[NAMES.index(n)] for n in targets)
        columns = [k * z[NAMES.index(n)] for n in controls]
        den, *coeff = witness([point], columns)
        for n, c in zip(controls, coeff, strict=True):
            if LABELS[NAMES.index(n)]:
                raise ValueError("A proposed control is a target")
            yield "|".join(targets), n, -c, den, f"{-c / den:.10f}", *map(int, z[NAMES.index(n)])


def signed_example(x):
    """One retrospective direction attaining the two-call upper bound."""
    tasks = x.sum((0, 2, 4))
    y = 2 * tasks[0] - tasks[2]
    if (NAMES[int(y.argmin())], NAMES[int(y.argmax())]) != ("wu8.merge", "vl9.mopd"):
        raise ValueError("Changed extremes")
    if len(set(map(int, y))) != len(y):
        raise ValueError("Tied signed scores")
    for j, i in enumerate(y.argsort(), start=1):
        yield NAMES[i], j, int(y[i]), score(y[i] / 384)
