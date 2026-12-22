"""Frozen study menus. Each row names alternatives fit without the test group."""

from pathlib import Path

from experiments.weighting.data import CAPS, SIZES, SUITES

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLAN = "26a67e714ff430ea4f66ce5588828cfadbf9e53a"
PLAN_HASH = "6b3171d1779d8fdfd2c4e94fe9a09a1b4922a5c4aab97217367df4af1a24a832"
BOOT = 2000
SEED = 13261222
DOMAINS = ("math", "code", "instruction")
TEACHERS = ("s_singlemath", "s_singlecode", "s_singleifeval")
MENU = (*TEACHERS, "s_pool", "s_dynamic", "s_route", "s_mdnorm")
PANEL = {
    "teacher": dict(zip(DOMAINS, ((t,) for t in TEACHERS), strict=True)),
    "integration": {"merge": ("merge_ta1",), "offline": ("sft_seqkd_s42",), "online": ("s_route",)},
    "routing": {"pool": ("s_pool",), "dynamic": ("s_dynamic",), "label": ("s_route",)},
    "weight": {
        "unit": ("s_route", "ctl_observe_s43", "ctl_observe_s44"),
        "adaptive": ("s_mdnorm", "ctl_dnorm_s43", "ctl_dnorm_s44"),
    },
}
CONTROLS = {
    "integration": ("merge_avg",),
    "weight": (
        "ctl_observe_s42",
        "s_route160",
        "s_mdnorm160",
        "ctl_fix21q_s42",
        "ctl_fixcal_s42",
        "ctl_fixif_s42",
        "ctl_fixmath_s42",
    ),
}
VIEWS = ("change", "endpoint", "mean", "centered", "caps", "short_test", "short_both")
# OpenBench comparisons. Each pair refers to a separate training project and size.
PROJECT = {
    "q4": "wu",
    "q8": "wu",
    "q9": "trung",
    "sm": "smol",
    "d2": "li",
    "d4": "li",
    "d9": "li",
    "tu": "tulu",
    "ol": "olmo",
}
PAIRS = {
    "joint": (("student", "mixed"), ("q4", "q8", "q9")),
    "merge": (("student", "merge"), ("q4", "q8", "sm", "d2", "d4", "d9")),
    "stage": (("preference", "final"), ("tu", "ol")),
}
LINES = {
    "q4": ("parent", "mopd", "mix", "merge"),
    "q8": ("parent", "mopd", "mix", "merge"),
    "q9": ("parent", "mopd", "mix"),
    "sm": ("parent", "mopd", "merge"),
    "tu": ("sft", "dpo", "rlvr"),
    "ol": ("sft", "dpo", "rlvr"),
    **{z: ("base", "label80", "sum", "mean") for z in ("d2", "d4", "d9")},
}


def comparisons(group):
    if group[0] == "d":
        return {
            "student": ("base", "label80"),
            "merge": ("base", "sum"),
            "average": ("base", "mean"),
        }
    if group in ("tu", "ol"):
        return {"preference": ("sft", "dpo"), "final": ("dpo", "rlvr")}
    return {
        k: ("parent", v)
        for k, v in (("student", "mopd"), ("mixed", "mix"), ("merge", "merge"))
        if v in LINES[group]
    }


def model(size, role):
    return f"q35_{size.lower()}_{role}"


def grid():
    return (SIZES, CAPS, tuple(SUITES))
