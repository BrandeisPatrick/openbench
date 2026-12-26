"""Predeclared, independent nearest-prototype calls and public replay."""

import itertools
import math
from collections import Counter
from statistics import fmean, pstdev

from . import design as d
from . import inputs
from .features import BLOCKS, SIMPLE, aggregate, diagnostics, selectors, vector
from .mask import roster


def fit_calls(prototypes, queries, blocks, source=None):
    """One prototype per cell. The test set supplies neither scales nor centering."""
    if set(prototypes) != set(d.CELLS):
        raise ValueError("Six labeled calibration prototypes required")
    if source is not None:
        if source not in d.PROCEDURES:
            raise ValueError("Unknown calibration procedure")
        prototypes = {k: v for k, v in prototypes.items() if k[0] == source}
    scales = {
        k: max(floor, pstdev(v[k] for v in prototypes.values()))
        for b in blocks.values()
        for k, floor in b.items()
    }

    def dist(x, y):
        return math.sqrt(
            fmean(fmean(((x[k] - y[k]) / scales[k]) ** 2 for k in b) for b in blocks.values())
        )

    limits = {
        c: min(dist(x, y) for a, y in prototypes.items() if a != c) / 2
        for c, x in prototypes.items()
    }

    # Binary detection only needs separation from the opposite reward source.
    binary = {
        c: min(
            dist(x, y) for a, y in prototypes.items() if (a[1] == "program") != (c[1] == "program")
        )
        / 2
        for c, x in prototypes.items()
    }
    rule_limits = {
        c: min(dist(x, y) for a, y in prototypes.items() if a[1] != c[1]) / 2
        for c, x in prototypes.items()
    }

    def call(x):
        ds = sorted((dist(x, v), k) for k, v in prototypes.items())
        near, c = ds[0]
        ok = near < limits[c] and near < ds[1][0]
        return dict(
            nearest=list(c),
            grading=("program" if c[1] == "program" else "hybrid") if near < binary[c] else None,
            grading_radius=binary[c],
            reward_rule=c[1] if near < rule_limits[c] else None,
            called=list(c) if ok else None,
            nearest_distance=near,
            runner_up=ds[1][0],
            radius=limits[c],
        )

    return {k: call(x) for k, x in sorted(queries.items())}


def blinded(data):
    """Only numeric summaries of answers and seed-one labels enter this function."""
    known = data["calibration"]
    arms = data["arms"]
    reference = data["reference"]
    if len(arms) != 12 or len(known) != 6 or not set(known).issubset(arms):
        raise ValueError("Unexpected blind panel sizes")
    uids = {p.uid for p in d.items("test")}
    for panel in (reference, *arms.values(), *data["controls"].values()):
        if set(panel) != uids:
            raise ValueError("Missing held-out question")
        for pair in panel.values():
            if [x["form"] for x in pair] != [0, 1] or [sum(x["t"]) for x in pair] != [
                d.ANCHOR_DRAWS,
                d.TWIN_DRAWS,
            ]:
                raise ValueError("Missing response slots")
    if set(data["controls"]) != {"temperature", "unchanged"} | {
        f"{r}_{k}" for r in d.RULES for k in (2, 3, 4)
    }:
        raise ValueError("Missing alternatives")
    if set(data["controls"]) & set(arms):
        raise ValueError("Leaked identification")
    v = {k: vector(reference, a) for k, a in (arms | data["controls"]).items()}
    prototypes = {tuple(c): v[k] for k, c in known.items()}
    queries = {k: x for k, x in v.items() if k not in known}
    results = {
        kind: fit_calls(prototypes, queries, blocks)
        for kind, blocks in (("six_blocks", BLOCKS), ("simple", SIMPLE))
    }
    # Both directions score *every* anonymous test policy. Only the resulting
    # fixed predictions are matched to the opposite procedure after reveal.
    crossed = {p: fit_calls(prototypes, queries, BLOCKS, p) for p in d.PROCEDURES}
    signs = {
        k: [diagnostics(reference, a, form) for form in (0, 1)]
        for k, a in (arms | data["controls"]).items()
    }
    return dict(
        inputs=d.digest(data), vectors=v, predictions=results, interactions=signs, crossed=crossed
    )


def tally(labels, calls, controls):
    if len(labels) != 6 or set(map(tuple, labels.values())) != set(d.CELLS):
        raise ValueError("Expected one test seed per combination")
    labels = [(k, labels[k]) for k in sorted(labels)]

    def count(field):
        matches = [(calls[k][field], truth) for k, truth in labels]
        return dict(
            joint=sum(pred == t for pred, t in matches),
            procedure=sum(bool(p) and p[0] == t[0] for p, t in matches),
            rule=sum(bool(p) and p[1] == t[1] for p, t in matches),
            abstain=sum(p is None for p, _ in matches),
            wrong=sum(p is not None and p != t for p, t in matches),
        )

    out = count("called")
    forced = count("nearest")
    perm = Counter()
    for permuted in itertools.permutations(truth for _, truth in labels):
        perm[sum(calls[k]["called"] == c for (k, _), c in zip(labels, permuted, strict=True))] += 1
    upper = sum(n for hit, n in perm.items() if hit >= out["joint"])
    false = sorted(k for k in controls if calls[k]["called"] is not None)
    return dict(
        screened=out,
        forced=forced,
        control_calls=false,
        controls=len(controls),
        permutation_tail=upper / 720,
        permutation_counts=[perm[i] for i in range(7)],
        joint_screen=out["joint"] >= 5 and not false,
    )


def grade_score(labels, calls, controls):
    trained = {k: "program" if r == "program" else "hybrid" for k, (_, r) in labels.items()}

    def confusion(field):
        result = {}
        for g in ("program", "hybrid"):
            decisions = [calls[k][field] for k, t in trained.items() if t == g]
            result[g] = {name: decisions.count(name) for name in ("program", "hybrid")}
            result[g]["abstain"] = decisions.count(None)
        return result

    normalized = {}
    for k in labels:
        normalized[k] = dict(
            calls[k], top="program" if calls[k]["nearest"][1] == "program" else "hybrid"
        )
    positives = [k for k in controls if calls[k]["grading"] == "hybrid"]
    calls = normalized
    screened = confusion("grading")
    # Reference distribution conditional on each method having one program cell.
    rows = [[k for k, (m, _) in labels.items() if m == p] for p in d.PROCEDURES]
    if [len(r) for r in rows] != [3, 3]:
        raise ValueError("Incomplete held-out method")
    total = screened["program"]["program"] + screened["hybrid"]["hybrid"]
    tail = 0
    for pair in itertools.product(*rows):
        hits = sum(calls[k]["grading"] == ("program" if k in pair else "hybrid") for k in trained)
        tail += int(hits >= total)
    return dict(
        screened=screened,
        forced=confusion("top"),
        hybrid_subtype=sum(
            calls[k]["reward_rule"] == rule for k, (_, rule) in labels.items() if rule != "program"
        ),
        false_training_flags=sorted(positives),
        control_count=len(controls),
        conditional_tail=tail / 9,
        conditional_permutations=9,
        trained_screen=screened["hybrid"]["hybrid"] >= 3 and screened["program"]["program"] == 2,
        historical_screen=screened["hybrid"]["hybrid"] >= 3
        and screened["program"]["program"] == 2
        and not positives,
    )


def report(data, pred, key):
    if pred != blinded(data):
        raise ValueError("Predictions differ from the sealed calculation")
    if d.digest(key) != data["commitment"]:
        raise ValueError("Incorrect assignment key")
    train = {a["id"]: [a["method"], a["rule"]] for a in key if a["seed"] == d.SEEDS[0]}
    hidden = {a["id"]: [a["method"], a["rule"]] for a in key if a["seed"] == d.SEEDS[1]}
    if (
        train != data["calibration"]
        or set(hidden) & set(train)
        or set(train) | set(hidden) != set(data["arms"])
    ):
        raise ValueError("Calibration leak")
    outcomes = {
        name: tally(hidden, calls, data["controls"]) for name, calls in pred["predictions"].items()
    }
    grading = {
        name: grade_score(hidden, calls, data["controls"])
        for name, calls in pred["predictions"].items()
    }
    transfer = {}
    for k, (method, _) in hidden.items():
        other = next(p for p in d.PROCEDURES if p != method)
        transfer[k] = pred["crossed"][other][k]
    # Score each selector against both one-method calibrations.
    transfer_controls = {
        p + "_" + name: pred["crossed"][p][name] for name in data["controls"] for p in d.PROCEDURES
    }
    grading["other_method"] = grade_score(hidden, transfer | transfer_controls, transfer_controls)
    expected = {
        k: {"program": "no call", "rescue": "negative", "bonus": "positive"}[r]
        for k, (_, r) in (train | hidden).items()
    }
    expected.update(temperature="no call", unchanged="no call")
    signs = pred["interactions"]
    return dict(
        grading=grading,
        analysis=outcomes,
        interaction_screen={
            "primary_matches": sum(
                signs[k][0]["direction"] == value for k, value in expected.items()
            ),
            "total": len(expected),
            "target_directions": sum(
                signs[k][0]["direction"] == v for k, v in expected.items() if v != "no call"
            ),
            "expected": expected,
        },
        predictions_hash=d.digest(pred),
        heldout=hidden,
    )


def public_inputs(root):
    def get(name, jobs):
        return inputs.verify(root, name, jobs, True)

    reference = aggregate(get("reference", d.schedule("reference")))
    controls = {"temperature": aggregate(get("temperature", d.schedule("temperature")))}
    controls.update(
        {k: aggregate(v) for k, v in selectors(get("rerank", d.schedule("rerank"))).items()}
    )
    arms = {k: aggregate(get(k, d.schedule("model", i))) for i, k in enumerate(roster(root))}
    return dict(
        plan=d.digest(d.read(root / "plan.json")),
        reference=reference,
        arms=arms,
        controls=controls,
        commitment=d.read(root / "roster.json")["commitment"],
        calibration=d.read(root / "calibration.json"),
    )


def predict(input_file, out):
    data = d.read(input_file)
    d.save(out, blinded(data))
    print("Sealed predictions", d.file_hash(out), flush=True)


def reveal(root, expected_hash):
    from .mask import assignments

    file = root / "predictions.json"
    if d.file_hash(file) != expected_hash:
        raise ValueError("Expected the saved prediction hash")
    data = d.read(root / "blind.json")
    result = report(data, d.read(file), assignments(root))
    d.save(root / "report.json", result)
    return result
