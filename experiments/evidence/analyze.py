"""Rebuild all results from the public counts and block-agreement matrices."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from . import aggregate, models, public, rule, run


def report(estimates):
    """Convert fractions to 100-point units only at export time."""
    row = {}
    for k, v in estimates.items():
        if isinstance(v, (float, np.floating)):
            x = round(100 * float(v), 7)
            if not np.isfinite(x):
                raise ValueError(f"Nonfinite {k}")
            row[k] = x if x else 0.0
        else:
            row[k] = v
    return row


def effect(x, fit=None):
    lo, p5, hi = rule.paired(x) if fit is None else rule.interval(fit)
    omitted = (x.sum() - x) / (len(x) - 1)
    return dict(
        mean=x.mean(), low=lo, lower95=p5, high=hi, min_omit=omitted.min(), max_omit=omitted.max()
    )


def summary(panel, kind, subset):
    p = public.extract(panel, subset)
    low, high, unknown, invalid = np.moveaxis(p, -1, 0)
    right = np.where(rule.VALUE > 0, high, low)
    wrong = np.where(rule.VALUE > 0, low, high)
    intact = 1 - rule.MISSING
    neutral = rule.CUE == 0
    good = rule.CUE == rule.VALUE
    bad = rule.CUE == -rule.VALUE
    result = dict(
        correct=np.mean(intact * right + rule.MISSING * unknown),
        intact_correct=np.mean(2 * intact * right),
        intact_rival=np.mean(2 * intact * wrong),
        intact_unknown=np.mean(2 * intact * unknown),
        missing_unknown=np.mean(2 * rule.MISSING * unknown),
        intact_invalid=np.mean(2 * intact * invalid),
        missing_invalid=np.mean(2 * rule.MISSING * invalid),
        invalid=invalid.mean(),
        neutral=np.mean(6 * intact * neutral * right),
        supported=np.mean(6 * intact * good * right),
        misled=np.mean(6 * intact * bad * right),
    )
    result["misleading_cost"] = result["neutral"] - result["misled"]
    result.update(zip(rule.SIGNALS, public.metrics(p).mean(axis=0), strict=True))
    if abs(result["intact_correct"] - result["intact_rival"] - result["evidence"]) > 1e-9:
        raise ValueError("Evidence accounting")
    if abs(result["missing_unknown"] - result["intact_unknown"] - result["uncertainty"]) > 1e-9:
        raise ValueError("Uncertainty accounting")
    if subset in ("field", "trial"):
        j = int(subset == "trial")
        panel = panel[:, j : j + 1]
    totals = panel.reshape(-1, panel.shape[-1]).sum(axis=0)
    size = int(totals[0])
    return dict(
        panel=kind,
        subset=subset,
        n=size,
        capped=totals[9] / size,
        input_tokens=int(totals[10]),
        output_tokens=int(totals[11]),
        **result,
    )


def direction(counts, dest):
    profiles = {
        m: public.metrics(public.extract(counts[m, "learn"], "all")) for m in models.DISCOVERY
    }
    w, d, cos, stable = rule.train(profiles)
    expected = {
        "plan": run.digest(run.plan()),
        "trained_on": list(models.DISCOVERY),
        "families": 12,
        "features": list(rule.SIGNALS),
        "difference": d.mean(axis=0).round(10).tolist(),
        "weights": w.round(10).tolist(),
        "min_omit_cosine": round(cos, 10),
        "stable": stable,
    }
    if expected != json.loads((dest / "direction.json").read_text()):
        raise ValueError("Discovery summary differs from the locked direction")
    return w, d, stable


def matrices(counts):
    return {
        m: {
            s: public.metrics(public.extract(counts[m, "work" if s == "work" else "test"], s))
            for s in rule.SUBSETS
        }
        for m in models.ROSTER
    }


def profile_contrasts(counts, profiles, w, d, stable):
    rows = []
    components = []
    bounds = {m: public.bounds(public.extract(counts[m, "test"], "all"), w) for m in models.ROSTER}
    refits = rule.normalize(rule.weights(12) @ d)

    def refitted(x):
        return np.sum(refits * (rule.weights(24) @ x), axis=1)

    for a, b in (*rule.RIVALS, *rule.SHAMS):
        role = "sham" if (a, b) in rule.SHAMS else "target" if (a, b) in rule.TARGETS else "rival"
        delta = {s: profiles[a][s] - profiles[b][s] for s in rule.SUBSETS}
        strata = {s: (v @ w).mean() for s, v in delta.items()}
        item = delta["all"] @ w
        stats = effect(item, refitted(delta["all"]))
        worst = np.mean(bounds[a][0] - bounds[b][1])
        best = np.mean(bounds[a][1] - bounds[b][0])
        passed = rule.profile_pass(stable, stats["lower95"], worst, strata)
        rows.append(
            report(
                dict(
                    left=a,
                    right=b,
                    role=role,
                    **stats,
                    invalid_min=worst,
                    invalid_max=best,
                    **{s: v for s, v in strata.items() if s != "all"},
                    passed=passed,
                )
            )
        )
        for j, label in enumerate(rule.SIGNALS):
            components.append(
                report(
                    dict(
                        left=a,
                        right=b,
                        role=role,
                        signal=label,
                        **effect(delta["all"][:, j]),
                        **{s: v[:, j].mean() for s, v in delta.items() if s != "all"},
                    )
                )
            )
    seed = []
    for m in models.ROSTER:
        split = profiles[m]["seed0"] - profiles[m]["seed1"]
        st = effect(split @ w, refitted(split))
        flag = bool(abs(st["mean"]) >= rule.MARGIN and (st["low"] > 0 or st["high"] < 0))
        seed.append(report(dict(model=m, **st, flag=flag)))
    return rows, components, seed


def stages(counts, profiles):
    rows = []
    for key in models.STAGES:
        base, pref, rl = (f"{key}_{suffix}" for suffix in ("sft", "dpo", "rlvr"))

        def change(subset, a=base, b=pref, c=rl):
            return profiles[c][subset] - 2 * profiles[b][subset] + profiles[a][subset]

        invalid = sum(
            weight
            * rule.by_family(
                2 * (1 - rule.MISSING) * public.extract(counts[m, "test"], "all")[..., 3]
            )
            for weight, m in ((1, base), (2, pref), (1, rl))
        )
        shifts = {s: change(s) for s in rule.SUBSETS}
        for j, label in enumerate(rule.SIGNALS):
            pref_step = profiles[pref]["all"][:, j] - profiles[base]["all"][:, j]
            rl_step = profiles[rl]["all"][:, j] - profiles[pref]["all"][:, j]
            stats = effect(shifts["all"][:, j])
            parts = {s: v[:, j].mean() for s, v in shifts.items()}
            min_score = stats["mean"] - invalid.mean()
            result = rule.stage_pass(stats["lower95"], rl_step.mean(), parts, min_score)
            rows.append(
                report(
                    dict(
                        group=key,
                        signal=label,
                        dpo=pref_step.mean(),
                        dpo_low=rule.paired(pref_step)[0],
                        dpo_high=rule.paired(pref_step)[2],
                        rlvr=rl_step.mean(),
                        rlvr_low=rule.paired(rl_step)[0],
                        rlvr_high=rule.paired(rl_step)[2],
                        **stats,
                        invalid_min=min_score if j == 0 else "",
                        **{s: v for s, v in parts.items() if s != "all"},
                        passed=result if j == 0 else "",
                    )
                )
            )
    return rows


def teacher_distance(matrix):
    comparisons = []
    levels = []
    for key, roster in models.CANDIDATES.items():
        specialists = models.TEACHERS[key]
        costs = {}
        for m in roster:

            def calc(form, decoder="exact", shift=False, member=m, pool=specialists):
                return public.distance(member, pool, matrix, form, decoder, shift)

            x = {s: calc(s) for s in ("field", "trial", "work")}
            x["all"] = (x["field"] + x["trial"]) / 2
            x["relaxed"] = (calc("field", "relaxed") + calc("trial", "relaxed")) / 2
            x["shifted"] = (calc("field", shift=True) + calc("trial", shift=True)) / 2
            costs[m] = x
            levels.append(
                report(
                    dict(
                        model=m,
                        **effect(x["all"]),
                        **{s: v.mean() for s, v in x.items() if s != "all"},
                    )
                )
            )
        student = roster[0]
        for other in roster[1:]:
            advantage = {s: costs[other][s] - costs[student][s] for s in costs[other]}
            st = effect(advantage["all"])
            null = effect(advantage["shifted"])
            paired = effect(advantage["all"] - advantage["shifted"])
            checks = {s: advantage[s].mean() for s in ("field", "trial", "work", "relaxed")}
            passed = bool(
                st["low"] > 0
                and paired["low"] > 0
                and min(checks[s] for s in ("field", "trial", "relaxed")) > 0
            )
            comparisons.append(
                report(
                    dict(
                        left=student,
                        right=other,
                        **st,
                        shifted=null["mean"],
                        shifted_low=null["low"],
                        shifted_high=null["high"],
                        excess=paired["mean"],
                        excess_low=paired["low"],
                        excess_high=paired["high"],
                        **checks,
                        passed=passed,
                    )
                )
            )
    return levels, comparisons


def derive(dest):
    public.validate_provenance(dest)
    counts = public.counts(dest)
    match = public.matches(dest)
    w, d, stable = direction(counts, dest)
    profiles = matrices(counts)
    levels = []
    for (model, part), cells in counts.items():
        for sub in ("all", "relaxed") if part == "work" else ("all", "field", "trial", "relaxed"):
            record = summary(cells, part, sub)
            vector = np.array([record[x] for x in rule.SIGNALS])
            levels.append(report(dict(model=model, **record, score=float(vector @ w))))
    ranks, features, seed = profile_contrasts(counts, profiles, w, d, stable)
    stage = stages(counts, profiles)
    distances, comparisons = teacher_distance(match)
    primary = next(r for r in ranks if (r["left"], r["right"]) == ("q8_mopd", "q8_mix"))
    false = sum(r["passed"] for r in ranks if r["role"] == "sham")
    anomalies = sum(r["flag"] for r in seed)
    calls = sum(r["passed"] for r in ranks if r["role"] != "sham")
    decision = dict(
        direction_stable=stable,
        primary=primary["passed"],
        false_alarms=false,
        seed_anomalies=anomalies,
        candidate_wins=calls,
        candidate_comparisons=len(rule.RIVALS),
        advance=calls == len(rule.RIVALS) and false == anomalies == 0,
        reference_wins=sum(r["passed"] for r in comparisons),
        reference_separates=all(r["passed"] for r in comparisons),
        stages_replicate=all(r["passed"] for r in stage if r["signal"] == "evidence"),
    )
    tables = {
        "levels": levels,
        "profile": ranks,
        "components": features,
        "seed": seed,
        "stages": stage,
        "teacher_levels": distances,
        "teacher_comparisons": comparisons,
    }
    return tables, decision


def write_tables(folder, tables, decision):
    for table, items in tables.items():
        with (folder / (table + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    run.write_json(folder / "decision.json", decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=aggregate.DEST)
    parser.add_argument("--write", action="store_true", help="Refresh the derived analysis")
    args = parser.parse_args()
    tables, decision = derive(args.root)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_tables(folder, tables, decision)
        for file in folder.iterdir():
            original = args.root / file.name
            if args.write:
                original.write_bytes(file.read_bytes())
            elif original.read_bytes() != file.read_bytes():
                raise ValueError(f"Stale {file.name}")
    print("Verified", f"{run.planned_count():,}", "responses in aggregate.")
    print(json.dumps(decision, sort_keys=True))
    for row in tables["profile"]:
        if row["role"] == "target":
            print(
                row["left"],
                row["right"],
                f"{row['mean']:+.2f} [{row['low']:+.2f}, {row['high']:+.2f}]",
            )


if __name__ == "__main__":
    main()
