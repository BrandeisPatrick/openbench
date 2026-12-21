"""Fit only the 4B discovery contrast. No held-out responses enter this calculation."""

import json

import numpy as np

from . import measure, models, probes, rule, run
from .cases import ROOT


def fit(responses):
    profiles = {k: rule.profile(responses[k]) for k in models.DISCOVERY}
    w, d, cos, stable = rule.train(profiles)
    return {
        "plan": run.digest(run.plan()),
        "trained_on": list(models.DISCOVERY),
        "families": 12,
        "features": list(rule.SIGNALS),
        "difference": d.mean(axis=0).round(10).tolist(),
        "weights": w.round(10).tolist(),
        "min_omit_cosine": round(cos, 10),
        "stable": stable,
    }


def learn(folder):
    responses = {}
    for name in models.DISCOVERY:
        # Validate each file but compute labels only on the independent discovery types.
        run.check(folder, name)
        y = np.empty(len(probes.tasks("learn")), dtype=np.uint8)
        for trial, row in run.records(folder, name):
            if row[0] != "learn":
                break
            y[row[1]] = measure.categories(row[6], row[5] == "stop", trial.order)[0]
        responses[name] = y.reshape(rule.shape("learn"))
    return fit(responses)


if __name__ == "__main__":
    folder = run.RUNS / run.NAME
    obj = learn(folder)
    output = ROOT / "results" / "direction.json"
    output.parent.mkdir(exist_ok=True)
    if output.exists() and json.loads(output.read_text()) != obj:
        raise ValueError("Existing direction differs")
    run.write_json(output, obj)
    print(json.dumps(obj, indent=2))
