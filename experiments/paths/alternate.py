"""Fit optional independent lexical models. Public records contain only grouped numbers."""

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

from experiments.evidence.routing.aggregate import compressed

from . import crossfit as c
from . import data as d
from . import extract, fit
from . import predictors as p

PIN = "62eccd923bb09b4882bcfded5ea6cc107b827fb1"
FILE = "alternate_scores.csv.gz"
META = "alternate_inputs.json"
HEADER = ("study", "engine", "group", "source", "case", "label", "hits12", "s0", "s1", "s2", "s3")
LEXICAL = ("opening", "full")
BENCHES = ("stages", "mean", "sum", "mixed")
GROUPS = {
    "release": ("opus",),
    "recipe": d.SIZES,
    "external": ("initial", "matched"),
    "stages": ("tu", "ol"),
    "mean": ("wu4", "wu8", "smol", *d.SIZES),
    "sum": ("wu4", "wu8", "smol", *d.SIZES),
    "mixed": ("wu4", "wu8", "vl9"),
}
PROJECTS = (("wu4", "wu8"), ("smol",), d.SIZES)


def design():
    for study, groups in GROUPS.items():
        for engine in ("ridge", "full") if study in BENCHES else LEXICAL:
            for group in groups:
                refs = ("same", "unseen")
                if study == "external" or group == "vl9":
                    refs = ("unseen",)
                elif study == "release":
                    refs = ("same",)
                for ref in refs:
                    yield study, engine, group, ref


def classifier(x, engine):
    if engine == "ridge":
        model = fit.fit(x)
        return lambda y: fit.predict([model], y)[..., 0, :]

    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def texts(v):
        raw = [unicodedata.normalize("NFKC", s).strip() for s in v.ravel()]
        return [s[:128] for s in raw] if engine == "opening" else raw

    labels = np.broadcast_to(np.arange(x.shape[1])[None, :, None], x.shape).ravel()
    transforms = [
        TfidfVectorizer(analyzer=analyzer, ngram_range=width, lowercase=False, min_df=2)
        for analyzer, width in (("word", (1, 2)), ("char", (3, 5)))
    ]
    strings = texts(x)
    train = hstack([v.fit_transform(strings) for v in transforms], format="csr")
    model = LogisticRegression(C=1, solver="lbfgs", tol=1e-6, max_iter=500).fit(train, labels)
    if model.n_iter_.max() >= 500:
        raise ValueError("Optimizer failed to converge")

    def predict(y):
        docs = texts(y)
        mat = hstack([v.transform(docs) for v in transforms], format="csr")
        return model.predict_proba(mat).reshape(*y.shape, x.shape[1])

    return predict


def transfer(study, name, answers):
    if study in ("mean", "sum"):
        means = [
            np.mean([answers[j] for j in group], axis=0) for group in PROJECTS if name not in group
        ]
        return np.mean(means, axis=0)
    return np.mean([v for j, v in answers.items() if j != name], axis=0)


def predictions(study, models, engine):
    q = len(next(iter(models.values())))
    folds = c.folds() if q == 96 else (np.arange(48) % 12 >= 6).astype(int)
    keys = [k for k in design() if k[:2] == (study, engine)]
    results = {k: np.full((*models[k[2]].shape, models[k[2]].shape[3]), np.nan) for k in keys}
    for part, t, w in np.ndindex(2, 3, 2):
        tr, te = (folds != part, t, w), (folds == part, t, w)
        train = {n: classifier(x[tr], engine) for n, x in models.items() if n != "vl9"}
        for name, v in models.items():
            answers = {j: f(v[te]) for j, f in train.items()}
            for k in keys:
                if k[2] == name:
                    results[k][te] = (
                        answers[name] if k[3] == "same" else transfer(study, name, answers)
                    )
        del train
    return results


def external(models, engine):
    for target, source in (("initial", "matched"), ("matched", "initial")):
        outputs = np.empty((*models[target].shape, 4))
        for t, w in np.ndindex(3, 2):
            fn = classifier(models[source][:, t, w], engine)
            outputs[:, t, w] = fn(models[target][:, t, w])
        yield ("external", engine, target, "unseen"), outputs


def samples(root):
    release = extract.initial(root)[:, :, :, 2:]
    matched = extract.matched(root)[0]
    yield "release", {"opus": release}
    idx = [d.OPEN.index(key) for key in p.CLASSES]
    qwen = {}
    repeat = {}
    for name in d.SIZES:
        x, _, y = extract.qwen(root, name)
        qwen[name] = x[:, :, :, idx, :2]
        repeat[name] = y
    yield "recipe", qwen
    yield "external", {"initial": release, "matched": matched}
    outside = {
        t.group: extract.stages(root, d.Panel("repeat", p.OLDER[t.group], 48, t.names, 4))
        for t in p.FOREIGN
    }
    roles = {t.group: t.names for t in p.FOREIGN}
    yield "stages", {g: outside[g] for g in GROUPS["stages"]}

    def pick(g, labels):
        return outside[g][:, :, :, [roles[g].index(j) for j in labels]]

    for kind in ("mean", "sum"):
        ids = [d.OPEN.index(j) for j in ("base", kind, "label80")]
        corpus = {g: pick(g, ("parent", "merge", "mopd")) for g in GROUPS[kind] if g not in d.SIZES}
        corpus.update({s: repeat[s][:, :, :, ids] for s in d.SIZES})
        yield kind, corpus
    yield "mixed", {g: pick(g, ("parent", "mix", "mopd")) for g in GROUPS["mixed"]}


def reduce(key, values):
    n, k = len(values), values.shape[-1]
    if not np.isfinite(values).all() or values.shape != (n, 3, 2, k, 4 if n == 48 else 2, k):
        raise ValueError("Missing classifier scores")
    z = np.rint(values * 10**8).astype(np.int64)
    chosen = z == z.max(-1, keepdims=True)
    votes = chosen * (12 // chosen.sum(-1, keepdims=True))
    correct = np.diagonal(votes.sum((1, 2, 4)), axis1=-2, axis2=-1)
    sums = z.sum((1, 2, 4))
    for i, j in np.ndindex(n, k):
        yield (*key, i, j, correct[i, j], *sums[i, j], *([""] if k == 3 else []))


def rows(root):
    for study, inputs in samples(root):
        for engine in ("ridge", "full") if study in BENCHES else LEXICAL:
            print("Fitting", study, engine, flush=True)
            if study == "external":
                for key, y in external(inputs, engine):
                    yield from reduce(key, y)
            else:
                for key, y in predictions(study, inputs, engine).items():
                    yield from reduce(key, y)


def metadata(out):
    return {
        "plan": PIN,
        "protocol_sha256": d.digest(d.ROOT / "alternatives.md"),
        "archives": d.digest(out / "inputs.json"),
        "scores": d.digest(out / FILE),
        "scale": 10**8,
        "fractional_hit_units": 12,
        "versions": {
            "scikit-learn": "1.7.2",
            "scipy": "1.16.3",
            "numpy": "2.3.5",
            "joblib": "1.5.2",
            "threadpoolctl": "3.6.0",
        },
    }


def export(root, out):
    d.verify(out)
    if (out / FILE).exists() or (out / META).exists():
        raise ValueError("Existing scores")
    compressed(out / FILE, HEADER, rows(root))
    (out / META).write_text(json.dumps(metadata(out), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.folder)
