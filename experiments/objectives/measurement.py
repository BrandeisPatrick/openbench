"""Measurements on anonymous profiles. Rows at index zero use all original questions."""

from itertools import product

import numpy as np

from . import design as d

VIEWS = ("accuracy", "length")
PARTS = ("centered", "means", "raw")
LEFT, RIGHT = np.array(d.PAIRS).T


def weights(n, boot, rng):
    rows = np.ones((boot + 1, n))
    rows[1:] = rng.multinomial(n, np.full(n, 1 / n), size=boot)
    return rows / n


def apply(w, z):
    if w.shape[1] != len(z):
        raise ValueError("Check question order")
    return (w @ z.reshape(len(z), -1)).reshape(len(w), *z.shape[1:])


def contrasts(points):
    return points[..., LEFT] - points[..., RIGHT]


def components(x, y, w):
    """For every target k, dot the training contrast with k minus the training midpoint.

    Input has question, size and class axes. Output has replicate, size, domain pair
    and anonymous target axes. A positive margin selects the first class. Subtracting
    two margins cancels the midpoint and gives the pair-ordering score.
    """
    if x.shape != y.shape or x.shape[1:] != (3, 3):
        raise ValueError("Expected paired question records")
    axis = contrasts(x)
    midpoint = (x[..., LEFT] + x[..., RIGHT]) / 2
    obs = y[..., None, :] - midpoint[..., None]
    raw = apply(w, axis[..., None] * obs)
    means = apply(w, axis)[..., None] * apply(w, obs)
    return raw - means, means, raw


def shuffle(x, y, order):
    """Preserve all student and all expert associations within their separate panels."""
    a, b = contrasts(x), contrasts(y)
    a, b = (z - z.mean(axis=0) for z in (a, b))
    out = np.empty((len(order), 3, 3))
    for start in range(0, len(order), 100):
        drawn = b[order[start : start + 100]]
        out[start : start + 100] = np.einsum("nsp,rnsp->rsp", a, drawn) / len(a)
    return out


def measure(records, cap, boot=d.BOOT, seed=d.SEED):
    rng, scramble = (np.random.default_rng(s) for s in (seed, seed + 1))
    # Keep one cap in memory. The two caps use identical resamples and permutations.
    domains = np.zeros((boot + 1, 3, len(d.NAMES), 3))
    sums = {}
    null = {}
    suite_order = []
    for i, name, grade, length in records:
        suite_order.append(name)
        n = len(grade)
        w = weights(n, boot, rng)
        domains[..., i // 2] += apply(w, grade[:, cap]) / 2
        order = scramble.permuted(np.broadcast_to(np.arange(n), (boot, n)), axis=1)
        for view, values in zip(VIEWS, (grade, length), strict=True):
            z = values[:, cap, :, 1:7] - values[:, cap, :, :1]
            by_role = z[..., :3], z[..., 3:6]
            for src in (0, 1):
                x = d.held_out(by_role[src][..., None])[..., 0]
                y = by_role[1 - src]
                for part, item in zip(PARTS, components(x, y, w), strict=True):
                    key = (src, view, part)
                    if key not in sums:
                        sums[key] = np.zeros((3, *item.shape))
                    sums[key][i // 2] += item / 2
                if src == 0:
                    if view not in null:
                        null[view] = np.zeros((3, boot, 3, 3))
                    null[view][i // 2] += shuffle(x, y, order) / 2
    if tuple(suite_order) != tuple(d.src.SUITES):
        raise ValueError("Unexpected suite order")
    return domains, sums, null


def subset(z, scope):
    """Choose the suites from the two *named* candidates, independent of assignments."""
    if z.shape[0] != 3 or z.shape[2:4] != (3, 3):
        raise ValueError("Unexpected domain grid")
    if scope == "all":
        return np.mean(z, axis=0)
    selected = np.empty_like(z[0])
    for p, (i, j) in enumerate(d.PAIRS):
        if scope == "outside":
            selected[:, :, p] = z[3 - i - j, :, :, p]
        elif scope == "inside":
            selected[:, :, p] = (z[i, :, :, p] + z[j, :, :, p]) / 2
        else:
            raise ValueError("Unknown subset")
    return selected


def pair_scores(margins):
    p = np.arange(len(d.PAIRS))
    return margins[..., p, LEFT] - margins[..., p, RIGHT]


def permuted_counts(margins):
    """Reassign all three student labels at each size. Hold the probe task fixed."""
    s = np.arange(3)[None, :, None]
    p = np.arange(3)[None, None, :]
    left = margins[s, p, d.PERMS[:, :, LEFT]]
    right = margins[s, p, d.PERMS[:, :, RIGHT]]
    return np.sum(left - right > d.EPS, axis=(1, 2))


def reference(kind, cap, method, observed, counts):
    if kind == "labels" and counts[0] != observed:
        raise ValueError("Identity permutation must match observed count")
    return dict(
        cap=cap,
        method=method,
        null=kind,
        observed=int(observed),
        mean=float(np.mean(counts)),
        at_least=int((counts >= observed).sum()),
        draws=len(counts),
    )


def paired(cap, sums, null):
    detail, totals, refs = [], [], []
    for src, view, scope, part in product((0, 1), VIEWS, ("outside", "inside", "all"), PARTS):
        key = dict(
            cap=cap,
            fit=d.ROUTES[src],
            test=d.ROUTES[1 - src],
            feature=view,
            probes=scope,
            part=part,
        )
        margins = subset(sums[src, view, part], scope)
        paired_diff = pair_scores(margins)
        side_a = margins[..., np.arange(3), LEFT]
        side_b = margins[..., np.arange(3), RIGHT]
        for case, vals in (
            ("order", paired_diff[..., None]),
            ("one", np.stack((side_a, -side_b), axis=-1)),
        ):
            hit = vals > d.EPS
            counts = hit.sum(axis=(1, 2, 3))
            totals.append(
                dict(
                    **key,
                    task=case,
                    n=hit[0].size,
                    **d.interval(counts),
                    ties=int((abs(vals[0]) <= d.EPS).sum()),
                )
            )
            if src == 0 and case == "order" and part == "centered" and scope == "outside":
                refs.append(
                    reference(
                        "questions",
                        cap,
                        view,
                        counts[0],
                        (subset(null[view], scope) > d.EPS).sum(axis=(1, 2)),
                    )
                )
                refs.append(reference("labels", cap, view, counts[0], permuted_counts(margins[0])))
        for s, (p, (a, b)) in product(range(3), enumerate(d.PAIRS)):
            v = paired_diff[:, s, p]
            detail.append(
                dict(
                    **key,
                    size=d.SIZES[s],
                    a=d.DOMAINS[a],
                    b=d.DOMAINS[b],
                    order=float(v[0]),
                    a_margin=float(side_a[0, s, p]),
                    b_margin=float(side_b[0, s, p]),
                    order_hit=int(v[0] > d.EPS),
                    single_hits=int(side_a[0, s, p] > d.EPS) + int(side_b[0, s, p] < -d.EPS),
                    bootstrap=float(np.mean(v[1:] > d.EPS)),
                )
            )
    return detail, totals, refs
