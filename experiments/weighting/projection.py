"""Compare paired accuracy changes after removing the mean change within every suite."""

from dataclasses import dataclass

import numpy as np

from . import data as d

REPLICATES = 20_000
SEED = 2026122207
EPS = 1e-6
DOMAIN = ("math", "code", "instructions")
REFERENCES = ("same", "other")
PRIMARY = ("dn_label", "dn_fixed", "dn_frozen")
# Each stored vector is already a difference from the corresponding Label run.
CHANGES = {
    "dn_label": ("dn42", None),
    "dn_fixed": ("dn42", "fixed"),
    "dn_frozen": ("dn42", "frozen"),
    "dn43_label": ("dn43", None),
    "dn44_label": ("dn44", None),
    "rerun_label": ("rerun", None),
    "fixed_label": ("fixed", None),
    "frozen_label": ("frozen", None),
    "math_only_label": ("math_only", None),
    "if_only_label": ("if_only", None),
}


@dataclass(frozen=True)
class Case:
    reference: str
    contrast: str
    size: str

    @property
    def seed(self):
        return {"dn43_label": 43, "dn44_label": 44}.get(self.contrast, 42)

    def sources(self):
        return [g for g in d.SIZES if (self.reference == "same") == (g == self.size)]


CASES = tuple(
    Case(r, c, g)
    for r in REFERENCES
    for c in CHANGES
    for g in d.SIZES
    if g != "9B" or "_only_" not in c
)


def pair(a, case):
    """One row per question for the given suite. No target seed in its reference."""
    source = []
    for g in case.sources():
        for seed in (42, 43, 44):
            if seed != case.seed:
                source.append(a[d.SIZES.index(g), d.DIFFS.index(f"dn{seed}")])
    m, n = CHANGES[case.contrast]
    target = a[d.SIZES.index(case.size)]
    y = target[d.DIFFS.index(m)]
    if n is not None:
        y = y - target[d.DIFFS.index(n)]
    return np.mean(source, axis=0), y


def sample_weights(rng, n, b):
    """Replicate 0 is the estimate. The next b rows are ordinary bootstrap frequencies."""
    idx = rng.integers(n, size=(b, n))
    idx += np.arange(b)[:, None] * n
    weights = np.empty((b + 1, n), float)
    weights[0] = 1 / n
    weights[1:] = np.bincount(idx.ravel(), minlength=b * n).reshape(b, n) / n
    return weights


def moments(x, y, w):
    """Recenter both changes inside each bootstrap sample."""
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("Unpaired arrays")
    z = np.concatenate((x, y, x * y, x * x), axis=0)
    mx, my, mxy, mxx = np.split(w @ z.T, 4, axis=1)
    return mxy - mx * my, mxx - mx * mx


def project(covariance, variance):
    """Average suite moments, then divide by the pooled within-suite reference SD."""
    v = variance.mean(0)
    if not np.all(v > 0) or not np.isfinite(covariance).all():
        raise ValueError("Undefined projection")
    return covariance.mean(0) / np.sqrt(v)


def slopes(data, cap):
    rng = np.random.Generator(np.random.PCG64(SEED))
    cov, var = [], []
    for s, (n, _) in d.SUITES.items():
        x, y = map(np.stack, zip(*(pair(data[cap, s], case) for case in CASES), strict=True))
        c, v = moments(x, y, sample_weights(rng, n, REPLICATES))
        cov.append(c)
        var.append(v)
    cov, var = np.stack(cov), np.stack(var)
    # The domain checks are descriptive point estimates. Each uses its own reference scale.
    c, v = cov[:, 0], var[:, 0]
    values = {"all": project(cov, var)}
    for i, domain in enumerate(DOMAIN):
        keep = np.arange(6) // 2 == i
        values[domain] = project(c[keep], v[keep])
        values["omit_" + domain] = project(c[~keep], v[~keep])
    return values


def score(row, main):
    if row.shape != (REPLICATES + 1,) or not np.isfinite(row).all():
        raise ValueError("Unexpected resampling output")
    lo, hi, adj_lo, adj_hi = np.sort(row[1:])[[499, 19499, 82, 19916]]
    return dict(
        estimate=row[0],
        low=lo,
        high=hi,
        adjusted_low=adj_lo if main else "",
        adjusted_high=adj_hi if main else "",
    )


def summarize(values, cap):
    rows = {}
    for ref in REFERENCES:
        for contrast in CHANGES:
            indices = [
                j for j, c in enumerate(CASES) if (c.reference, c.contrast) == (ref, contrast)
            ]
            for ix in [[j] for j in indices] + [indices]:
                case = CASES[ix[0]]
                size = case.size if len(ix) == 1 else "pooled"
                main = cap == 16384 and contrast in PRIMARY and size == "pooled"
                measurements = score(values["all"][:, ix].mean(axis=1), main)
                for name, scores in values.items():
                    if name != "all":
                        measurements[name] = scores[ix].mean()
                rows[ref, contrast, size] = dict(
                    cap=cap,
                    reference=ref,
                    contrast=contrast,
                    size=size,
                    sizes=len(indices) if size == "pooled" else 1,
                    held_seed=case.seed,
                    **measurements,
                    passed="",
                )
    return rows


def decisions(rows):
    results = {}
    for ref in REFERENCES:
        tests = {}
        for contrast in PRIMARY:
            main = rows[ref, contrast, "pooled"]
            required = [main["adjusted_low"]]
            required.extend(rows[ref, contrast, g]["estimate"] for g in d.SIZES)
            if contrast == "dn_label":
                required.extend(rows[ref, f"dn{s}_label", "pooled"]["estimate"] for s in (43, 44))
            main["passed"] = tests[contrast] = bool(min(required) > EPS)
        results[ref] = {"comparisons": tests, "distinguishes_both_fixed": all(tests.values())}
    return results


def compute(data):
    summaries = {cap: summarize(slopes(data, cap), cap) for cap in d.CAPS}
    calls = decisions(summaries[16384])
    rows = []
    for cap in d.CAPS:
        for r in summaries[cap].values():
            rows.append(
                {
                    k: (round(float(v), 7) or 0.0) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )
    return rows, calls
