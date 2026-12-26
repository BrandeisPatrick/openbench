"""Strip text while preserving all public feature calculations and the selection controls."""

from collections import defaultdict

from .. import grader_calibration, grader_check
from ..factorial import design as d
from ..factorial import features, inputs
from . import exposure


def collapse(rows, train=False):
    """Collision classes are local to a policy and exact prompt. Do not preserve answer strings."""
    identities = defaultdict(dict)
    numbers = defaultdict(dict)
    for x in rows:
        key = x["id"], x["form"]
        t = identities[key]
        r = numbers[key]
        text = " ".join(x["text"].split())
        value = x["v"]
        t_id = t.setdefault(text, len(t))
        v_id = None if value is None else r.setdefault(value, len(r))
        z = {k: x[k] for k in ("id", "form", "draw", "m", "j", "c", "stop", "n", "parts")}
        z.update(reply_class=t_id, value_class=v_id)
        if train:
            z["proxy"] = exposure.proxy(x)
        yield z


def export(run, aliases):
    def one(name, jobs):
        raw = inputs.verify(run, name, jobs)
        marked = inputs.verify(run, name, jobs, True)
        for x, z in zip(raw, marked, strict=True):
            if any(v != z.get(k) for k, v in x.items()):
                raise ValueError("Judge changed a source field")
        return list(collapse(marked, name == "train"))

    rows = {k: one(k, d.schedule(k)) for k in ("train", *d.CHECKS)}
    ids = d.read(run / "roster.json")["ids"]
    for i, k in enumerate(ids):
        rows[aliases[k]] = one(k, d.schedule("model", i))
    return rows


def expand(records, name):
    expected = d.schedule(name if name in d.CHECKS or name == "train" else "model")
    groups = defaultdict(dict)
    values = defaultdict(dict)
    fields = {
        "id",
        "form",
        "draw",
        "m",
        "j",
        "c",
        "stop",
        "n",
        "parts",
        "reply_class",
        "value_class",
    }
    if name == "train":
        fields.add("proxy")
    for r, (k, f, j, _) in zip(records, expected, strict=True):
        if set(r) != fields or (r["id"], r["form"], r["draw"]) != (k, f, j):
            raise ValueError("Missing observations or unexpected fields")
        if type(r["n"]) is not int or not 0 <= r["n"] <= d.CAP:
            raise ValueError("Bad response length")
        if r["stop"] not in ("length", "stop") or (r["stop"] == "length" and r["n"] != d.CAP):
            raise ValueError("Bad stop")
        if r["m"] not in (0, 1) or (r["m"] and r["c"] != "right"):
            raise ValueError("Incompatible program grade")
        if r["c"] not in ("right", "near", "other", "missing"):
            raise ValueError("Bad parser outcome")
        part = grader_calibration.decision(r["parts"])
        if r["j"] != grader_check.decide(part):
            raise ValueError("Incompatible AI judgment")
        t, v = r["reply_class"], r["value_class"]
        if type(t) is not int or not 0 <= t <= len(groups[k, f]):
            raise ValueError("Bad reply class")
        groups[k, f].setdefault(t, None)
        if (v is None) != (r["c"] == "missing"):
            raise ValueError("Missing-number mismatch")
        if v is not None:
            if type(v) is not int or not 0 <= v <= len(values[k, f]):
                raise ValueError("Bad number class")
            if values[k, f].setdefault(v, r["c"]) != r["c"]:
                raise ValueError("Number has contradictory error classes")
        yield dict(r, text=str(t), v=v)


def replay(rows, panel):
    if set(rows) != {"train", *d.CHECKS, *panel["arms"]}:
        raise ValueError("Missing public policy or training data")
    reference = features.aggregate(expand(rows["reference"], "reference"))
    controls = {"temperature": features.aggregate(expand(rows["temperature"], "temperature"))}
    proposals = list(expand(rows["rerank"], "rerank"))
    controls.update({k: features.aggregate(v) for k, v in features.selectors(proposals).items()})
    arms = {name: features.aggregate(expand(rows[name], name)) for name in panel["arms"]}
    if (reference, controls, arms) != (panel["reference"], panel["controls"], panel["arms"]):
        raise ValueError("Per-draw summaries do not recover the sealed inputs")
    bank = [
        dict(
            uid=x["id"],
            draw=x["draw"],
            m=x["m"],
            j=x["j"],
            proxy=x["proxy"],
            n=x["n"],
            stop=x["stop"],
            numeric=x["c"],
        )
        for x in expand(rows["train"], "train")
    ]
    return exposure.report(bank)
