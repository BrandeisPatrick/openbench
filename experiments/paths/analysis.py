"""Calculate all recorded paths, including the unchanged-source and false-path checks."""

from itertools import combinations

import numpy as np

from experiments.confirm import design as matched
from experiments.shift import design as initial
from experiments.weighting.data import CAPS

from . import ancillary, branches, grades, stages
from . import data as d
from . import geometry as g
from .statistics import interval, number, numbers, resample

TEXT_HEADER = (
    "panel group path view n family ab bc ac gap low high turn turn_low turn_high position relative"
)
SIGN_HEADER = (
    "panel group test view k n score determinant tie_rate e_value batches batch_e "
    "threshold lower_score lower_exception lower_tv batch_lower"
)


def timing(key, n, k, resamples):
    gap, turn, loc = g.coordinates(resamples)
    return (
        *key,
        n,
        k,
        *numbers(resamples[0]),
        *numbers(interval(gap, k)),
        *numbers(interval(turn, k)),
        number(loc[0]),
        number(2 * turn[0] / resamples[0, :2].sum() if resamples[0, :2].sum() > 0 else np.nan),
    )


def batch_scores(x, panel):
    """A coarser sensitivity to dependence. Batches are given equal weight."""
    if panel == "initial":
        first = np.asarray(initial.selected("45", "pilot"))
        rest = np.asarray(initial.selected("45", "rest"))
        return np.array([x[first].mean(), x[rest].mean()])
    if panel in ("matched", "alternate", "settings"):
        return np.array([x[list(matched.cases(i))].mean() for i in range(4)])
    raise ValueError("No Opus batches for this panel")


def sign_rows(key, k, values, is_service=False):
    """Values have a separate problem axis, followed by view and three statistics."""
    for v, view in enumerate(d.VIEWS):
        z = values[:, v]
        x = z[:, 0]
        b = ()
        if is_service:
            b = batch_scores(x, key[0])
        threshold = (
            (160 if key[0] == "settings" else 80) if key[2] in ("four", "one_release") else None
        )
        bounds = ("",) * 5
        if threshold:
            lower = g.lower_limit(x, threshold)
            bounds = (
                threshold,
                *numbers([lower, lower / k, lower / (2 * k), g.lower_limit(b, threshold)]),
            )
        yield (
            *key,
            view,
            k,
            len(x),
            *numbers(z.mean(axis=0)),
            f"{g.evalue(x):.10e}",
            len(b) if len(b) else "",
            number(g.evalue(b)) if len(b) else "",
            *bounds,
        )


def subset_scores(grams, k):
    """All subsets of k from four labels, equally weighted."""
    return np.mean(
        [g.parity(g.take(grams, g.indexed(idx, 2))) for idx in combinations(range(4), k)], axis=0
    )


def parts(gram):
    """First and last draw pairs in a four-draw triple."""
    return [g.take(gram, g.indexed([0, 1, 2], 4, (i, i + 1))) for i in (0, 2)]


def paths(panel):
    if panel.models == d.OPEN:
        return d.RECIPES
    if panel.models == d.STAGES:
        return {"stages": (0, 1, 2)}
    return {
        "_".join(panel.models[i : i + 3]): tuple(range(i, i + 3))
        for i in range(len(panel.models) - 2)
    }


def evaluate(out=d.OUT):
    timer, details, signs, swaps, routes, split = [], [], [], [], [], []
    rng = np.random.default_rng(d.SEED)
    for panel in d.PANELS:
        full = d.read(panel, out)
        is_opus = panel.group == "opus"
        base = panel.name, panel.group
        if is_opus:
            four = g.take(full, g.indexed(range(len(panel.models) - 4, len(panel.models)), 2))
            for k in (3, 4):
                z = subset_scores(four, k)
                signs.extend(sign_rows((*base, "four"), k, z.mean((1, 2)), True))
                for v, view in enumerate(d.VIEWS):
                    for t, name in enumerate(d.TASKS):
                        split.append((*base, view, k, name, *numbers(z[:, t, :, v].mean((0, 1)))))
                    for i, group in enumerate(z[:, :, :, v, 0].mean((1, 2))):
                        details.append((*base, view, k, i, number(group)))
        for label, models in paths(panel).items():
            key = (*base, label)
            grams = g.take(full, g.indexed(models, panel.draws))
            blocks = parts(grams) if panel.draws == 4 else [grams]
            score = np.mean([g.parity(block) for block in blocks], axis=0)
            signs.extend(sign_rows(key, 3, score.mean((1, 2)), is_opus))
            distances = g.distances(grams) * 100
            estimates = resample(distances.mean((1, 2)))
            family = 9 if panel.models == d.OPEN else 6 if is_opus else 2
            for v, view in enumerate(d.VIEWS):
                timer.append(timing((*key, view), panel.n, family, estimates[:, v]))
            for i, task in enumerate(d.TASKS):
                timer.append(
                    timing((*key, task), panel.n, family, resample(distances[:, i, :, 0].mean(1)))
                )
            for i in range(2):
                timer.append(
                    timing(
                        (*key, f"wording{i + 1}"),
                        panel.n,
                        family,
                        resample(distances[:, :, i, 0].mean(1)),
                    )
                )
            if panel.draws == 4:
                for i, b in enumerate(blocks):
                    z = g.distances(b)[:, :, :, 0].mean((1, 2))
                    timer.append(timing((*key, f"pair{i + 1}"), panel.n, family, 100 * resample(z)))
            if panel.models == d.OPEN:
                for j in (1, 2):
                    mixed = g.router(grams, j / 3, rng)
                    sim = 100 * g.distances(mixed).mean((1, 2))
                    sim_score = g.parity(mixed).mean((1, 2))
                    for v, view in enumerate(d.VIEWS):
                        row = timing((*key, view), panel.n, 9, resample(sim[:, v]))
                        routes.append(
                            (
                                *row,
                                j,
                                number(sim_score[:, v, 0].mean()),
                                f"{g.evalue(sim_score[:, v, 0]):.10e}",
                            )
                        )
        if panel.models == d.OPEN:
            for a, (_, b, _) in d.RECIPES.items():
                for c, (_, _, e) in d.RECIPES.items():
                    scores = 100 * g.distances(g.take(full, g.indexed((0, b, e), 4))).mean((1, 2))
                    for v, view in enumerate(d.VIEWS):
                        gap, turn, loc = g.coordinates(scores[:, v].mean(0))
                        swaps.append((*base, a, c, view, *numbers([gap, turn, loc])))
    for name, z in ancillary.same_version(out):
        for k in (3, 4):
            signs.extend(sign_rows(("settings", name, "one_release"), k, subset_scores(z, k), True))
    return timer, signs, routes, swaps, details, split


def grade_rows(out):
    x = grades.estimates(out)
    for c, p, s, r in np.ndindex(2, 2, 3, 3):
        key = (CAPS[c], d.SIZES[s], tuple(d.RECIPES)[r], branches.POSITIONS[p])
        yield timing(key, 1243, 9, x[:, c, p, s, r])


def tables(source=d.OUT):
    from experiments.alignment.data import encode

    d.verify(source)
    ancillary.checked(source)
    files = {}

    def add(name, header, rows):
        files[name + ".csv"] = encode(header.split(), rows)

    timer, signs, routes, swaps, details, split = evaluate(source)
    add("timing", TEXT_HEADER, timer)
    add("sources", SIGN_HEADER, signs)
    add("routers", TEXT_HEADER + " thirds score e_value", routes)
    add("swaps", "panel group middle end view gap turn position", swaps)
    add("by_problem", "panel group view k case score", details)
    add("by_task", "panel group view k task score determinant tie_rate", split)
    add("grades", TEXT_HEADER, grade_rows(source))
    individual, paired, summary, baselines = branches.results(source)
    columns = "measure panel view reference "
    add("individual", columns + "group target gap low high best decision", individual)
    add("paired", columns + "group contrast gap low high direction", paired)
    add(
        "matches",
        columns + "correct targets decisions errors paired pairs adaptive_on_fixed fixed",
        summary,
    )
    add("baselines", columns + "group contrast raw suite_means centered overall", baselines)
    add("stages", TEXT_HEADER + " invalid_a invalid_b invalid_c", stages.rows(source, timing))
    add("settings", TEXT_HEADER, stages.prompt_rows(source, timing))
    return files
