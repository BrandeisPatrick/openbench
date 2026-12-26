"""Secondary check. Recompute anonymous predictions without the original graders or parent."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean

from .factorial import design as d
from .factorial.features import BLOCKS
from .factorial.inputs import PROBLEMS
from .factorial.recover import fit_calls, grade_score

VISIBLE = {k: BLOCKS[k] for k in ("diversity", "near", "length")} | {
    "wording": {"change_right": 0.02, "change_length": 0.04}
}
FIELDS = (*VISIBLE["diversity"], *VISIBLE["near"], "log_tokens", "cap")


def strip(data):
    def remove(panel):
        return {
            uid: [{k: form["stats"][k] for k in FIELDS} for form in pair]
            for uid, pair in panel.items()
        }

    return dict(
        arms={k: remove(x) for k, x in data["arms"].items()},
        controls={k: remove(x) for k, x in data["controls"].items()},
        calibration=data["calibration"],
        commitment=data["commitment"],
    )


def describe(panel):
    x = [PROBLEMS[k].steps for k in sorted(panel)]
    values = {field: [fmean(z[field] for z in panel[k]) for k in sorted(panel)] for field in FIELDS}
    result = {field: fmean(seq) for field, seq in values.items()}
    for orig, name in (("log_tokens", "change_length"), ("right", "change_right")):
        result[name] = fmean(abs(panel[k][0][orig] - panel[k][1][orig]) for k in sorted(panel))
    dx = [i - fmean(x) for i in x]
    result["difficulty"] = sum(a * b for a, b in zip(dx, values["log_tokens"], strict=True)) / sum(
        a * a for a in dx
    )
    return result


def predict(packet):
    known = packet["calibration"]
    values = {k: describe(v) for k, v in (packet["arms"] | packet["controls"]).items()}
    ref = {tuple(label): values[k] for k, label in known.items()}
    calls = fit_calls(ref, {k: v for k, v in values.items() if k not in known}, VISIBLE)
    return {"inputs": d.digest(packet), "calls": calls}


def evaluate(packet, results, key):
    if d.digest(key) != packet["commitment"] or results != predict(packet):
        raise ValueError("Incorrect identity commitment or predictions")
    labels = {a["id"]: [a["method"], a["rule"]] for a in key if a["seed"] == d.SEEDS[1]}
    return grade_score(labels, results["calls"], packet["controls"])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("blind", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    clean = strip(d.read(args.blind))
    d.save(args.out / "limited.json", clean)
    d.save(args.out / "limited-predictions.json", predict(clean))
    print("Prediction digest", d.file_hash(args.out / "limited-predictions.json"))


if __name__ == "__main__":
    main()
