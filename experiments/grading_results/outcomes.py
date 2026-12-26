"""Recreate the primary result and predeclared diagnostics from a verified blind panel."""

import csv
import io
import itertools
import math
from collections import Counter, defaultdict
from statistics import fmean

from .. import grader_access
from ..factorial import design as d
from ..factorial import features, recover
from . import seal


def csv_text(rows):
    buf = io.StringIO(newline="")
    fieldnames = list(rows[0])
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for x in rows:
        if set(x) != set(fieldnames):
            raise ValueError("Non-uniform table")
        writer.writerow(x)
    return buf.getvalue()


def truth_checks(panel, labels):
    want = {(s, p, r) for s in d.SEEDS for p, r in d.CELLS}
    got = {(x["seed"], x["method"], x["rule"]) for x in labels}
    if len(labels) != 12 or want != got or d.digest(labels) != panel["commitment"]:
        raise ValueError("The public labels disagree with the sealed commitment")
    if set(x["id"] for x in labels) != set(panel["arms"]) or len({x["salt"] for x in labels}) != 1:
        raise ValueError("Incorrect identity set")
    for x in labels:
        if x["id"] in panel["calibration"]:
            if [x["method"], x["rule"]] != panel["calibration"][x["id"]] or x["seed"] != d.SEEDS[0]:
                raise ValueError("Changed calibration labels")
        elif x["seed"] != d.SEEDS[1]:
            raise ValueError("Invalid test split")


def by_method(hidden, pred, controls, *, same):
    out = {}
    for k, (method, _) in hidden.items():
        source = method if same else next(m for m in d.PROCEDURES if m != method)
        out[k] = pred["crossed"][source][k]
    reference = {p + "_" + k: pred["crossed"][p][k] for k in controls for p in d.PROCEDURES}
    return {**out, **reference}, sorted(reference)


def all_calls(panel, full, limited, labels):
    truth_checks(panel, labels)
    official = recover.report(panel, full, labels)
    targets = official["heldout"]
    controls = sorted(panel["controls"])
    secondary = grader_access.evaluate(grader_access.strip(panel), limited, labels)
    same, matched = by_method(targets, full, controls, same=True)
    across, shifted = by_method(targets, full, controls, same=False)
    variants = {
        "six_blocks": (full["predictions"]["six_blocks"], controls),
        "simple": (full["predictions"]["simple"], controls),
        "no_graders": (limited["calls"], controls),
        "same_method": (same, matched),
        "other_method": (across, shifted),
        **{k: (v, controls) for k, v in seal.length_check(panel, full).items()},
    }
    summaries = {}
    calls = []
    for name, (rows, alternatives) in variants.items():
        if set(rows) != set(targets) | set(alternatives):
            raise ValueError("Missing targets or controls")
        summaries[name] = recover.grade_score(targets, rows, alternatives)
        for k in sorted(rows):
            x = rows[k]
            method, rule = targets.get(k, ("none", "none"))
            tag = "control" if k in alternatives else ("program" if rule == "program" else "hybrid")
            force = "program" if x["nearest"][1] == "program" else "hybrid"
            verdict = x["grading"] or "abstain"
            is_correct = int(tag == verdict) if tag != "control" else ""
            calls.append(
                dict(
                    analysis=name,
                    id=k,
                    actual=tag,
                    method=method,
                    rule=rule,
                    nearest_method=x["nearest"][0],
                    nearest_rule=x["nearest"][1],
                    forced=force,
                    decision=verdict,
                    correct=is_correct,
                    nearest=x["nearest_distance"],
                    radius=x["grading_radius"],
                    rule_call=x["reward_rule"] or "abstain",
                    joint_method=x["called"][0] if x["called"] else "abstain",
                    joint_rule=x["called"][1] if x["called"] else "abstain",
                )
            )
    if (
        any(summaries[k] != v for k, v in official["grading"].items())
        or secondary != summaries["no_graders"]
    ):
        raise ValueError("Computed grade score mismatch")
    return official, summaries, calls


def table_summary(scores):
    out = []
    for name, v in scores.items():
        h = v["screened"]["hybrid"]
        m = v["screened"]["program"]
        u = v["forced"]
        out.append(
            dict(
                analysis=name,
                ai_hits=h["hybrid"],
                ai_errors=h["program"],
                ai_abstain=h["abstain"],
                program_hits=m["program"],
                program_errors=m["hybrid"],
                program_abstain=m["abstain"],
                forced_ai_hits=u["hybrid"]["hybrid"],
                forced_program_hits=u["program"]["program"],
                rule_hits=v["hybrid_subtype"],
                false_ai=len(v["false_training_flags"]),
                control_evaluations=v["control_count"],
                tail_numerator=round(v["conditional_tail"] * 9),
                trained_pass=int(v["trained_screen"]),
                historical_pass=int(v["historical_screen"]),
            )
        )
    return out


def panel_values(panel, full, labels):
    truth = {x["id"]: x for x in labels}
    vectors = {**full["vectors"], "parent": features.vector(panel["reference"], panel["reference"])}
    out = []
    signs = []
    pools = {"parent": panel["reference"], **panel["arms"], **panel["controls"]}
    for k in sorted(vectors):
        info = truth.get(k, {})
        expected = {"program": "no call", "rescue": "negative", "bonus": "positive"}.get(
            info.get("rule")
        )
        meta = dict(
            id=k,
            role=(
                "calibration"
                if k in panel["calibration"]
                else "target"
                if k in truth
                else "parent"
                if k == "parent"
                else "control"
            ),
            method=info.get("method", "none"),
            rule=info.get("rule", "none"),
        )
        out.append({**meta, **{name: vectors[k][name] for name in sorted(vectors[k])}})
        if k == "parent":
            continue
        for form, t in enumerate(full["interactions"][k]):
            counts = [sum(z[form]["t"][i] for z in pools[k].values()) for i in range(4)]
            signs.append(
                dict(
                    **meta,
                    form=form,
                    n00=counts[0],
                    n01=counts[1],
                    n10=counts[2],
                    n11=counts[3],
                    expected=expected
                    or ("no call" if k in ("unchanged", "temperature") else "exploratory"),
                    **t,
                )
            )
    return out, signs


def omit_template(panel):
    """Leave out each three-question template simultaneously for every policy. Descriptive only."""
    groups = defaultdict(set)
    for p in d.items("test"):
        groups[p.family].add(p.uid)
    if len(groups) != 16 or {len(k) for k in groups.values()} != {3}:
        raise ValueError("Changed template design")
    pools = {**panel["arms"], **panel["controls"]}
    known = panel["calibration"]
    out = []
    for family, skip in sorted(groups.items()):

        def trim(x, skip=skip):
            return {k: v for k, v in x.items() if k not in skip}

        base = trim(panel["reference"])
        vectors = {k: features.vector(base, trim(v)) for k, v in pools.items()}
        ref = {tuple(c): vectors[k] for k, c in known.items()}
        test = {k: v for k, v in vectors.items() if k not in known}
        calls = recover.fit_calls(ref, test, features.BLOCKS)
        for name, t in sorted(calls.items()):
            out.append(
                dict(
                    omitted=family,
                    id=name,
                    called=t["grading"] or "abstain",
                    forced="program" if t["nearest"][1] == "program" else "hybrid",
                    nearest=t["nearest_distance"],
                    radius=t["grading_radius"],
                )
            )
    return out


def paired_effects(panel, labels):
    """Matched descriptive contrasts, with all templates weighted equally."""
    index = {(x["method"], x["seed"], x["rule"]): x["id"] for x in labels}
    tasks = d.items("test")
    data = panel["arms"]
    results = []
    for method, seed, rule in itertools.product(d.PROCEDURES, d.SEEDS, ("rescue", "bonus")):
        p = index[method, seed, "program"]
        h = index[method, seed, rule]
        for name in (
            "program",
            "judge",
            "both",
            "judge_only",
            "program_only",
            "right",
            "missing",
            "cap",
            "log_tokens",
        ):
            effects = defaultdict(list)
            for x in tasks:

                def rate(k, uid=x.uid, field=name):
                    return fmean(q["stats"][field] for q in data[k][uid])

                effects[x.family].append(rate(h) - rate(p))
            v = [fmean(values) for values in effects.values()]
            omit = [fmean(v[:i] + v[i + 1 :]) for i in range(len(v))]
            results.append(
                dict(
                    method=method,
                    seed=seed,
                    rule=rule,
                    measurement=name,
                    difference=fmean(v),
                    minimum_omitting_one=min(omit),
                    maximum_omitting_one=max(omit),
                    positive=sum(x > 0 for x in v),
                    negative=sum(x < 0 for x in v),
                    n_templates=len(v),
                )
            )
    return results


def consistency_check(calls, summary):
    """Recount the main confusion matrices from emitted rows without calling the classifier."""
    for t in summary:
        rows = [x for x in calls if x["analysis"] == t["analysis"]]
        decisions = Counter((x["actual"], x["decision"]) for x in rows)
        if (
            len(rows) != 6 + t["control_evaluations"]
            or decisions["control", "hybrid"] != t["false_ai"]
        ):
            raise ValueError("Control mismatch")
        for target, total, key, opp in (
            ("hybrid", 4, "ai", "program"),
            ("program", 2, "program", "hybrid"),
        ):
            correct = decisions[target, target]
            wrong = decisions[target, opp]
            abstain = decisions[target, "abstain"]
            forced = sum(x["actual"] == target and x["forced"] == target for x in rows)
            if (correct, wrong, abstain, forced) != (
                t[key + "_hits"],
                t[key + "_errors"],
                t[key + "_abstain"],
                t["forced_" + key + "_hits"],
            ) or correct + wrong + abstain != total:
                raise ValueError("Trained decisions mismatch")
        for z in rows:
            if not (math.isfinite(z["nearest"]) and math.isfinite(z["radius"])):
                raise ValueError("Non-finite separation")
            if z["decision"] != (z["forced"] if z["nearest"] < z["radius"] else "abstain"):
                raise ValueError("Invalid decision")
