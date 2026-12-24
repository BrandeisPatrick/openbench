"""Optional re-fit on archived openings, one task and wording at a time. No network."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.evidence.routing import features

from . import data as d
from . import extract
from . import predictors as p


def atoms(text):
    for j, part in enumerate(features.features(text)):
        for key, x in part.items():
            yield (j, key), x


def fit(inputs):
    """Ridge with one-hot outcomes. Return primal weights for cheap scoring."""
    if inputs.ndim != 3 or inputs.shape[1] not in (3, 4):
        raise ValueError("Expected problems, three or four labels and draws")
    xs = inputs.ravel()
    k = inputs.shape[1]
    y = np.broadcast_to(np.eye(k)[None, :, None, :], (*inputs.shape, k)).reshape(-1, k)
    columns = defaultdict(list)
    for i, x in enumerate(xs):
        for k, v in atoms(x):
            columns[k].append((i, v))
    features.features.cache_clear()
    # Assemble X X^T by sparse columns, treating common features as a dense block.
    common = np.zeros((len(xs), sum(len(col) >= 32 for col in columns.values())))
    kernel = np.zeros((len(xs), len(xs)))
    count = 0
    coded = {}
    for key, col in columns.items():
        ix, w = zip(*col, strict=True)
        ix = np.asarray(ix)
        w = np.asarray(w)
        coded[key] = (ix, w)
        if len(ix) >= 32:
            common[ix, count] = w
            count += 1
        else:
            kernel[ix[:, None], ix] += w[:, None] * w
    kernel += common @ common.T
    kernel /= 3
    if not np.allclose(kernel.diagonal(), 1, atol=1e-12, rtol=0):
        raise ValueError("Invalid kernel")
    kernel += np.eye(len(kernel))
    weights = np.linalg.solve(kernel, y)
    if np.max(abs(kernel @ weights - y)) > 1e-10:
        raise ValueError("Fit failed")
    return {k: (w @ weights[idx]) / 3 for k, (idx, w) in coded.items()}


def predict(estimators, texts):
    """Return one score per label, model and independent query."""
    keys = dict.fromkeys(k for model in estimators for k in model)
    codes = {k: i for i, k in enumerate(keys)}
    k = len(next(iter(estimators[0].values())))
    terms = np.zeros((len(keys) + 1, len(estimators), k))
    for j, model in enumerate(estimators):
        for key, vector in model.items():
            terms[codes[key], j] = vector
    total = np.empty((texts.size, len(estimators), k))
    for start in range(0, texts.size, 128):
        part = texts.ravel()[start : start + 128]
        ids = []
        mass = []
        offsets = []
        for s in part:
            offsets.append(len(ids))
            for key, v in atoms(s):
                ids.append(codes.get(key, -1))
                mass.append(v)
        features.features.cache_clear()
        values = np.asarray(mass)[:, None, None] * terms[ids]
        total[start : start + len(part)] = np.add.reduceat(values, offsets, axis=0)
    return total.reshape(*texts.shape, len(estimators), k)


def panels(root):
    idx = [d.OPEN.index(x) for x in p.CLASSES]
    train = {}
    test = {}
    for size in d.SIZES:
        initial, _, repeat = extract.qwen(root, size)
        train[size] = initial[:, :, :, idx, :2]
        test["repeat", size] = repeat
    for spec in p.FOREIGN:
        panel = d.Panel("repeat", p.OLDER[spec.group], 48, spec.names, 4)
        test[spec.panel, spec.group] = extract.stages(root, panel)
    test["initial", "opus"] = extract.initial(root)[:, :, :, 2:]
    test["matched", "opus"], test["alternate", "opus"] = extract.matched(root)
    train["initial"] = test["initial", "opus"]
    train["matched"] = test["matched", "opus"]
    if len(test) != len(d.SIZES) + len(p.FOREIGN) + 3 or any(
        test[t.panel, t.group].shape != t.shape[:-1] for t in p.TESTS
    ):
        raise ValueError("Test allocation mismatch")
    if any(m.shape != (96, 3, 2, 4, 2) for m in train.values()):
        raise ValueError("Wrong training allocation")
    return train, test


def run(root):
    train, test = panels(root)
    scores = {t: np.empty(t.shape) for t in p.TESTS}
    for task, wording in np.ndindex(3, 2):
        print("Scoring", d.TASKS[task], wording, flush=True)
        models = {k: fit(x[:, task, wording]) for k, x in train.items()}
        recipes = [models[s] for s in d.SIZES]
        for (name, group), v in test.items():
            sub = v[:, task, wording]
            specialists = recipes if group != "opus" else []
            if group == "opus":
                specialists = [models["matched" if name == "initial" else "initial"]]
                if name != "initial":
                    specialists = [*recipes, *specialists]
            values = predict(specialists, sub)
            for t, arr in scores.items():
                if (t.panel, t.group) != (name, group):
                    continue
                if t.model == "same":
                    estimate = values[..., d.SIZES.index(group), :]
                elif t.model == "other":
                    estimate = values[
                        ..., [i for i, s in enumerate(d.SIZES) if s != group], :
                    ].mean(-2)
                elif t.model == "foreign":
                    estimate = values[..., :3, :].mean(-2)
                else:
                    estimate = values[..., -1, :]
                arr[:, task, wording] = estimate
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    d.verify(args.folder)
    p.write(run(args.runs), args.folder)
