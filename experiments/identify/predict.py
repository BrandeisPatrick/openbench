"""Give each anonymous observation the nearest label learned outside its group."""

from collections import defaultdict
from itertools import chain

import numpy as np

from . import design as d

TOL = 1e-10


def squared(a, b):
    """Squared distance on the last axis. Other dimensions may broadcast."""
    return np.square(np.asarray(a) - b).sum(axis=-1)


def classify(observations, prototypes):
    """No labels, filenames, parent IDs or constraint on class frequencies at inference."""
    if (
        prototypes.shape[-2] < 2
        or observations.shape[-1] != prototypes.shape[-1]
        or not np.isfinite(observations).all()
        or not np.isfinite(prototypes).all()
    ):
        raise ValueError("Incomplete measurements or menu")
    dist = squared(observations[..., None, :], prototypes)
    labels = np.argmin(dist, axis=-1)
    ranked = np.partition(dist, 1, axis=-1)
    margin = ranked[..., 1] - ranked[..., 0]
    return np.where(margin > TOL, labels, -1), margin


def name(options, idx):
    return options[int(idx)] if idx >= 0 else "unresolved"


def paired(a, b, proto):
    """Difference in joint assignment cost. Never used in the single-candidate test."""
    aligned = squared(a, proto[0]) + squared(b, proto[1])
    swapped = squared(a, proto[1]) + squared(b, proto[0])
    delta = float(swapped - aligned)
    return ("correct" if delta > TOL else "reversed" if delta < -TOL else "unresolved", delta)


def representation(means, reference):
    """Input is task x [repeat before, forms before, repeat after, forms after, cross]."""
    r0, w0, r1, w1, cross = means.T
    if reference:
        return np.stack([r1 - r0, w1 - w0, (r1 + r0) / 2 - cross], axis=-1).ravel()
    return np.stack([r1, w1], axis=-1).ravel()


def split_questions(part):
    i = np.arange(48)
    if part == "all":
        return i
    if part == "early":
        return i[i % 12 < 6]
    if part == "late":
        return i[i % 12 >= 6]
    raise ValueError("Unknown half")


def project_centers(x, projects, classes, test):
    """Exclude whole projects and weight training projects equally across their sizes."""
    sources = sorted({d.PROJECT[g] for g in projects} - {d.PROJECT[test]})
    if not sources:
        raise ValueError("No held-out transfer possible")
    means = []
    for p in sources:
        group = [g for g in projects if d.PROJECT[g] == p]
        means.append(np.mean([[x[g, k] for k in classes] for g in group], axis=0))
    return np.mean(means, axis=0), sources


def openings(blocks):
    rows = []
    for part in ("all", "early", "late"):
        cases = split_questions(part)
        for view in ("change", "endpoint"):
            x = {
                k: representation(v[cases].mean(axis=0), view == "change")
                for k, v in blocks.items()
            }
            for problem, (options, projects) in d.PAIRS.items():
                for g in projects:
                    centers, sources = project_centers(x, projects, options, g)
                    chosen, margin = paired(*(x[g, k] for k in options), centers)
                    tests = [(k, k, chosen, margin) for k in options]
                    if problem == "joint" and g in ("q4", "q8"):
                        tests.append(("merge", "other", "", None))
                    if problem == "merge" and g.startswith("d"):
                        flag, diff = paired(x[g, options[0]], x[g, "average"], centers)
                        tests.append(("average", "merge", flag, diff))
                    for role, expected, flag, gap in tests:
                        idx, m = classify(x[g, role], centers)
                        rows.append(
                            dict(
                                problem=problem,
                                view=view,
                                part=part,
                                group=g,
                                training="+".join(sources),
                                candidate=role,
                                expected=expected,
                                predicted=name(options, idx),
                                margin=float(m),
                                assignment=flag,
                                pair_margin=gap,
                            )
                        )
    return rows


def opening_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["candidate"] in d.PAIRS[r["problem"]][0]:
            groups[r["problem"], r["view"], r["part"]].append(r)
    for (problem, view, part), group in groups.items():
        pairs = [r for r in group if r["candidate"] == d.PAIRS[problem][0][0]]
        yield dict(
            problem=problem,
            view=view,
            part=part,
            n=len(group),
            correct=sum(r["predicted"] == r["expected"] for r in group),
            pairs=len(pairs),
            assigned=sum(r["assignment"] == "correct" for r in pairs),
        )


def suite_means(scores, boot=d.BOOT, seed=d.SEED):
    """Output axes: observed/resampled, model, cap, correct/truncated, suite."""
    rng = np.random.default_rng(seed)
    nmodels = scores[next(iter(d.SUITES))].shape[-1]
    out = np.empty((boot + 1, nmodels, 2, 2, len(d.SUITES)))
    for j, (s, (n, draws)) in enumerate(d.SUITES.items()):
        x = scores[s]
        if x.shape != (n, 2, 2, nmodels):
            raise ValueError("Mismatched problem dimensions")
        y = x.transpose(0, 3, 1, 2).reshape(n, -1)
        out[0, :, :, :, j] = y.mean(axis=0).reshape(nmodels, 2, 2) * (100 / draws)
        for start in range(1, boot + 1, 250):
            block = out[start : start + 250, :, :, :, j]
            hist = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
            block[:] = (hist @ y).reshape(block.shape) * (100 / (draws * n))
    return out


def features(data, names, candidates, view, test):
    """Extract one vector per model, using only its own initial model where required."""
    if view not in d.VIEWS:
        raise ValueError("Unknown representation")
    cap = int(view == "short_both" or (test and view == "short_test"))
    a = data[:, :, cap, int(view == "caps")]
    vectors = {}
    for size in d.SIZES:
        base = a[:, names.index(d.model(size, "base"))]
        for role in candidates:
            m = d.model(size, role)
            if m not in names:
                if size == "9B" and role in {"ctl_fixif_s42", "ctl_fixmath_s42"}:
                    continue
                raise ValueError("Missing intervention " + m)
            raw = a[:, names.index(m)]
            delta = raw - base
            if view == "endpoint":
                v = raw
            elif view == "mean":
                v = delta.mean(axis=-1, keepdims=True)
            elif view == "centered":
                v = delta - delta.mean(axis=-1, keepdims=True)
            else:
                v = delta
            vectors[size, role] = v
    return vectors


def outside(x, size, classes):
    """Train without the target size. Equal weights across sizes and within-class seeds."""
    train = [s for s in d.SIZES if s != size]
    if len(train) != 2:
        raise ValueError("Unknown target size")
    prototypes = []
    for choices in classes.values():
        prototypes.append(np.mean([x[s, t] for s in train for t in choices], axis=0))
    return np.stack(prototypes, axis=-2)


def controlled(data, names):
    forecasts = []
    counts = []
    checks = []
    for task, classes in d.PANEL.items():
        options = list(classes)
        roles = list(chain.from_iterable(classes.values()))
        controls = d.CONTROLS.get(task, ())
        original = {}
        for view in d.VIEWS:
            train = features(data, names, roles, view, False)
            test = features(data, names, [*roles, *controls], view, True)
            hits = []
            flipped = 0
            changes = []
            for size in d.SIZES:
                centroids = outside(train, size, classes)
                for label, members in classes.items():
                    for role in members:
                        ix, margin = classify(test[size, role], centroids)
                        successful = ix == options.index(label)
                        hits.append(successful)
                        if view == "change":
                            original[size, role] = ix
                        changed = ix != original[size, role]
                        flipped += int(changed[0])
                        changes.append(changed)
                        forecasts.append(
                            dict(
                                task=task,
                                view=view,
                                size=size,
                                model=role,
                                expected=label,
                                predicted=name(options, ix[0]),
                                margin=float(margin[0]),
                                bootstrap_correct=float(successful[1:].mean()),
                                changed=int(changed[0]),
                            )
                        )
                for role in controls:
                    if (size, role) not in test:
                        continue
                    ix, margin = classify(test[size, role], centroids)
                    checks.append(
                        dict(
                            task=task,
                            view=view,
                            size=size,
                            model=role,
                            predicted=name(options, ix[0]),
                            margin=float(margin[0]),
                            bootstrap_last=float(np.mean(ix[1:] == len(options) - 1)),
                        )
                    )
            h = np.sum(hits, axis=0)
            delta = np.sum(changes, axis=0)
            lo, hi = np.quantile(h[1:], [0.025, 0.975], method="inverted_cdf")
            cl, ch = np.quantile(delta[1:], [0.025, 0.975], method="inverted_cdf")
            counts.append(
                dict(
                    task=task,
                    view=view,
                    n=len(hits),
                    classes=len(options),
                    correct=int(h[0]),
                    low=int(lo),
                    high=int(hi),
                    changed=flipped,
                    changed_low=int(cl),
                    changed_high=int(ch),
                )
            )
    return forecasts, counts, checks
