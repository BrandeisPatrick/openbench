"""Exploratory specialist calibration. A threshold is distinct from a direction."""

from itertools import product

import numpy as np

from . import breadth as b
from . import design as d
from . import gains
from .published import SCORES


def ratios(x, scale):
    ok = (scale > d.EPS).all(axis=-1)
    return x / np.where(scale > d.EPS, scale, 1.0), ok


def midpoint(z):
    return tuple(np.flatnonzero(z > 0.5)) if np.all(abs(z - 0.5) > d.EPS) else ()


def encode(z):
    """Scalar score for one domain or all domains. A partial set has no exact match."""
    on = z > 0.5
    ties = (abs(z - 0.5) <= d.EPS).any(axis=-1)
    n = on.sum(axis=-1)
    return np.where(
        ties, -1, np.where(n == z.shape[-1], z.shape[-1], np.where(n == 1, on.argmax(axis=-1), -1))
    )


def classify(x, scales):
    z, valid = ratios(x, scales)
    return {
        name: np.where(valid, code, -1)
        for name, code in [("direction", b.breadth(z)[0]["direction"]), ("midpoint", encode(z))]
    }


def fmt(z):
    return " ".join(f"{v:.6f}" for v in z)


def assess(study, panel, model, target, x, scale, source, names, role):
    z, valid = ratios(x, scale)
    if not valid:
        raise ValueError("Invalid expert scale in " + panel)
    mid = midpoint(z)
    return dict(
        study=study,
        panel=panel,
        role=role,
        model=model,
        truth=target,
        source=source,
        changes=fmt(x),
        scales=fmt(scale),
        ratios=fmt(z),
        raw=b.name(b.breadth(x)[0]["direction"], names),
        all_positive=b.name(b.breadth(x)[0]["all_positive"], names),
        direction=b.name(b.breadth(z)[0]["direction"], names),
        midpoint="all"
        if len(mid) == len(names)
        else "+".join(names[i] for i in mid) or "unresolved",
        min_distance=float(abs(x - 0.5 * scale).min()),
    )


def calibration(cap, p):
    tag = "li" + str(cap)
    g = p - p[..., :1, :]
    scales = (g[:, :, 1:4, :]).diagonal(axis1=-2, axis2=-1)
    cases = []
    summaries = []
    for ref, basis in (("local", scales), ("other_sizes", d.held_out(scales[..., None])[..., 0])):
        for role, index, truth in (
            ("student", slice(4, 7), np.arange(3)),
            ("combined", slice(7, 11), np.full(4, 3)),
            ("merge", slice(11, 13), np.full(2, 3)),
        ):
            x = g[:, :, index]
            for i, j in product(range(3), range(len(truth))):
                cases.append(
                    assess(
                        tag,
                        d.SIZES[i],
                        d.NAMES[index][j],
                        b.name(truth[j], d.DOMAINS),
                        x[0, i, j],
                        basis[0, i],
                        ref,
                        d.DOMAINS,
                        role,
                    )
                )
            for rule, codes in classify(x, basis[:, :, None, :]).items():
                hit = (codes == truth).sum(axis=(1, 2))
                bad = (basis[1:] <= d.EPS).any(axis=-1)
                summaries.append(
                    dict(
                        cap=cap,
                        role=role,
                        source=ref,
                        rule=rule,
                        n=3 * len(truth),
                        **d.interval(hit),
                        invalid_size_draws=int(bad.sum()),
                        draws=len(bad),
                    )
                )
    return cases, summaries, scales[0]


def diagonal(name):
    data = np.array(SCORES[name]) / 1000
    return np.diag(data[1:] - data[0])


def external(li_scales):
    for r in b.broad_rows():
        study, panel, role = r["study"], r["group"], r["role"]
        names = b.MAPPINGS[study]
        if study == "sun":
            if panel == "sun_experts":
                continue
            refs = {"local": diagonal("sun_experts"), "li_mean": li_scales.mean(axis=0)}
        elif study.startswith("wu"):
            source = study + (
                "_lora" if panel.endswith("full") and r["kind"] == "single" else "_full"
            )
            refs = {source: diagonal(source)}
        elif study == "wang":
            if r["kind"] == "single":
                continue
            refs = {"local": diagonal("wang")}
        elif study.startswith("hua") or study == "ma":
            refs = {"routed_rl": np.array(gains.BROAD[study + "_rl"]) / 1000}
        else:
            raise ValueError(study)
        for ref, scales in refs.items():
            x = np.array(r["changes"].split(), float)
            yield assess(study, panel, role, r["truth"], x, scales, ref, names, r["kind"])


def serve(scales):
    for r in b.cap_only():
        if r["group"] != "selected":
            continue
        s = next(i for i, t in enumerate(d.SIZES) if r["role"].startswith(d.src.model(t, "")))
        yield assess(
            "cap_only",
            d.SIZES[s],
            r["role"],
            "no_training",
            np.array(r["changes"].split(), float),
            scales[s],
            "local",
            d.DOMAINS,
            "serving",
        )


def summary(rows):
    by = {(r["study"], r["source"], r["role"]) for r in rows}
    for study, source, kind in sorted(by):
        part = [r for r in rows if (r["study"], r["source"], r["role"]) == (study, source, kind)]
        for method in ("raw", "all_positive", "direction", "midpoint"):
            hits = sum(r[method] == r["truth"] for r in part)
            yield dict(
                study=study,
                source=source,
                role=kind,
                method=method,
                n=len(part),
                hits=hits,
                all_calls=sum(r[method] == "all" for r in part),
                partial_calls=sum("+" in r[method] for r in part),
                unresolved=sum(r[method] == "unresolved" for r in part),
            )


def assignments(table, ref):
    scales = np.diag(ref)
    for key, g in table.items():
        truth = tuple(sorted(b.ABBR[v] for v in key))
        x, valid = ratios(g, scales)
        if valid:
            direct = next(
                c["predicted"] for c in b.decode(key, x, np.eye(3)) if c["rule"] == "direction"
            )
            mid = b.as_label(midpoint(x))
        else:
            direct = mid = "unresolved"
        record = dict(
            model=key,
            truth=b.as_label(truth),
            scaled_direction=direct,
            midpoint=mid,
            valid=int(valid),
            ratios=fmt(x) if valid else "",
            min_distance=float(abs(g - 0.5 * scales).min()),
        )
        for line in b.decode(key, g, ref):
            record[line["rule"]] = line["predicted"]
        yield {"dictionary": "", "unit_dictionary": "", **record}


def configurations():
    """The duplicate math row differs by one hundredth on a single puzzle test."""
    for omit in [None, *range(len(b.TESTS)), "duplicate"]:
        raw = dict(gains.SEVEN)
        if omit == "duplicate":
            raw["M"] = gains.ADDITIONAL["base_math"]
        tab = {k: b.average(v, omit) for k, v in raw.items()}
        ref = np.stack([tab[t] for t in "MCP"])
        name = "none" if omit is None else ("duplicate" if omit == "duplicate" else b.TESTS[omit])
        for item in assignments(tab, ref):
            group = "fit" if len(item["model"]) == 1 else "mixture"
            yield dict(omitted=name, group=group, **item)
        if omit is None:
            for key, v in gains.ADDITIONAL.items():
                if key in ("base_math", "base_puzzle"):
                    continue
                task = "M" if key.split("_")[1] in {"dsr", "countdown", "math"} else "P"
                item = next(assignments({task: b.average(v)}, ref))
                item["model"] = key
                yield dict(omitted=name, group="extra", **item)


def thresholds():
    values = {k: b.average(v) for k, v in gains.SEVEN.items()}
    keys = [k for k in values if len(k) > 1]
    for i, t in enumerate("MCP"):
        scale = values[t][i]
        negatives = [k for k in keys if t not in k]
        positives = [k for k in keys if t in k]
        low = max(values[k][i] for k in negatives)
        high = min(values[k][i] for k in positives)
        yield dict(
            domain=b.TASKS[i],
            scale=float(scale),
            absent=float(low),
            present=float(high),
            lower=float(low / scale),
            upper=float(high / scale),
            margin=float(min(0.5 * scale - low, high - 0.5 * scale)),
        )


def edges():
    table = {k: b.average(v) for k, v in gains.SEVEN.items()}
    ref = np.stack([table[t] for t in "MCP"])
    scalars = np.diag(ref)
    for src, tar in product(table, repeat=2):
        a, c = map(set, (src, tar))
        if not a < c or len(c - a) != 1:
            continue
        truth = b.TASKS[b.ABBR[next(iter(c - a))]]
        diff = table[tar] - table[src]
        start = set(midpoint(table[src] / scalars))
        end = set(midpoint(table[tar] / scalars))
        step = (
            b.as_label(sorted(end - start))
            if start < end and len(end - start) == 1
            else "unresolved"
        )
        yield dict(
            source=src,
            target=tar,
            truth=truth,
            shares_calibration=int(len(a) == 1),
            change=fmt(diff),
            raw=d.label(b.best(diff)[0], b.TASKS),
            scaled=d.label(b.best(diff / scalars)[0], b.TASKS),
            reference=d.label(b.project(diff, ref)[0], b.TASKS),
            midpoint=step,
        )
