"""Fixed menus, training families and source checks."""

import hashlib
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

from experiments.identify import design as src
from experiments.identify import records

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PLAN = "30de61a38073f56254f0220d57538b57e05c4659"
BREADTH_PLAN = "00a022fb3a3543f1cb9e076b48ba43f8d9605674"
SCALE_PLAN = "225f626b7acade11643d08700ee56bf18ed23c43"
CHANGES_PLAN = "3decfa00ecca1d1361453860d474d063c046d5e3"
CHECKS = {
    ROOT / "changes.md": "2b76574c00dec64d35282dec5f9bb7cb8c64d93e76e3a9d9ae8668c7820704fc",
    ROOT / "scale.md": "78e7409349a2c4134f5506679ebe524fef4e120ac8dcf3642938f37f82cae050",
    ROOT / "breadth.md": "4b2ce7e89c273fc9b27a7f48813f8cd41c4a72e3f469105908a0d363cd8bf699",
    ROOT / "protocol.md": "de9b6676370a2224d89efd6608d96cef7e34c80fc3828988cb3311f51596b8dc",
    src.RESULTS / records.RAW: "44400b923cfc85debcba81e93faf8efcbd41b1b53af49c107a625793e81e375e",
    src.RESULTS
    / records.TOKENS: "4d184ea91f768401c3e950f5707f59eb9411028de1b9b36d9fe37db0d2758b1e",
}
SIZES = src.SIZES
CAPS = src.CAPS
DOMAINS = src.DOMAINS
EXPERTS = ("t_math", "t_code", "t_ifeval")
STUDENTS = src.TEACHERS
MIXED = ("s_route", "s_mdnorm", "s_pool", "s_dynamic", "merge_avg", "merge_ta1")
NAMES = ("base", *EXPERTS, *STUDENTS, *MIXED)
ROUTES = ("expert", "student")
PAIRS = tuple(combinations(range(3), 2))
PERMS = np.array(list(product(permutations(range(3)), repeat=3)))
SEED = 20261223
BOOT = 2000
EPS = 1e-10


def inputs():
    for path, expected in CHECKS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Source or plan has changed: " + path.name)
    names, grades = records.read_grades(src.RESULTS / records.RAW)
    tokens = records.read_tokens(src.RESULTS / records.TOKENS, names)
    ix = [[names.index(src.model(size, role)) for role in NAMES] for size in SIZES]
    if len(set(np.ravel(ix))) != 39 or len(set(NAMES)) != 13:
        raise ValueError("Incomplete or overlapping model groups")
    for i, (suite, (_, draws)) in enumerate(src.SUITES.items()):
        if suite not in ("aime25", "aime26", "lcb_v5", "lcb_v6", "ifeval", "ifbench"):
            raise ValueError("Unknown domain")
        accuracy = grades[suite][:, :, 0, :][:, :, ix] * (100 / draws)
        length = np.log(tokens[suite][:, :, ix] / draws)
        yield i, suite, accuracy, length


def nearest(x, labels):
    """Return one decision per point with no requirement on label frequencies."""
    sq = ((x[..., :, None, :] - labels[..., None, :, :]) ** 2).sum(axis=-1)
    if not np.isfinite(sq).all() or sq.shape[-1] < 2:
        raise ValueError("Need finite profiles and at least two labels")
    order = np.partition(sq, 1, axis=-1)
    return np.where(order[..., 1] - order[..., 0] > EPS, sq.argmin(axis=-1), -1)


def top(x):
    two = np.partition(x, -2, axis=-1)
    gap = two[..., -1] - two[..., -2]
    return np.where(gap > EPS, x.argmax(axis=-1), -1), gap


def held_out(values):
    """Mean over the two unused Qwen3.5 sizes. Last two axes are label, feature."""
    if values.shape[-3] != 3:
        raise ValueError("Unexpected number of sizes")
    return (np.roll(values, 1, axis=-3) + np.roll(values, -1, axis=-3)) / 2


def interval(y):
    y = np.asarray(y)
    low, high = np.quantile(y[1:], [0.025, 0.975], method="inverted_cdf")
    return {"hits": int(y[0]), "low": int(low), "high": int(high)}


def label(j, names=DOMAINS):
    return names[int(j)] if j >= 0 else "unresolved"
