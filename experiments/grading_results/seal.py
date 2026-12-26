"""Publish anonymous sufficient statistics and prediction receipts before opening the labels."""

import argparse
import gzip
import json
from pathlib import Path

from .. import grader_access
from ..factorial import design as d
from ..factorial import features, mask, recover

ROOT = Path(__file__).resolve().parent / "results"


def predictions(panel):
    full = recover.blinded(panel)
    limited = grader_access.predict(grader_access.strip(panel))
    return full, limited


def encoded(obj):
    return (d.canonical(obj) + "\n").encode()


def dump(panel, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if load(path) != panel:
            raise ValueError("Public panel has changed")
    else:
        path.write_bytes(gzip.compress(encoded(panel), compresslevel=9, mtime=0))


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        return json.load(fp)


def alias(panel, commit):
    # Public IDs break links to the private models and generation order.
    key = mask.names(panel["arms"], panel["calibration"])
    pub = dict(
        plan=panel["plan"],
        commitment=commit,
        controls=panel["controls"],
        reference=panel["reference"],
        arms={key[k]: v for k, v in panel["arms"].items()},
        calibration={key[k]: v for k, v in panel["calibration"].items()},
    )
    return key, pub


def verify_alias(orig, public, key):
    def rename(x):
        if isinstance(x, dict):
            return {key.get(k, k): rename(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rename(v) for v in x]
        return x

    for a, b in zip(orig, public, strict=True):
        if rename({k: v for k, v in a.items() if k != "inputs"}) != {
            k: v for k, v in b.items() if k != "inputs"
        }:
            raise ValueError("Aliases changed a prediction")


def length_check(panel, full):
    """Sensitivity analysis. Both rules retain capped responses in every denominator."""
    known = panel["calibration"]
    v = full["vectors"]
    calibration = {tuple(label): v[k] for k, label in known.items()}
    unknown = {k: x for k, x in v.items() if k not in known}
    stripped = {
        b: {k: q for k, q in group.items() if k != "change_length"}
        for b, group in features.BLOCKS.items()
        if b != "length"
    }
    return {
        name: recover.fit_calls(calibration, unknown, blocks)
        for name, blocks in (
            ("without_length", stripped),
            ("length_only", {"length": features.BLOCKS["length"]}),
        )
    }


def compute(panel):
    full, limited = predictions(panel)
    return dict(
        blinded=d.digest(panel),
        panel_predictions=d.digest(full),
        length_sensitivity=d.digest(length_check(panel, full)),
        restricted=d.digest(grader_access.strip(panel)),
        restricted_predictions=d.digest(limited),
        public_commitment=panel["commitment"],
        plan=panel["plan"],
    )


def check(root=ROOT):
    meta = d.read(root / "receipt.json")
    panel = load(root / "blind.json.gz")
    if d.digest(d.read(root / "plan.json")) != panel["plan"]:
        raise ValueError("Wrong published protocol")
    if compute(panel) != meta["canonical_hashes"]:
        raise ValueError("Sealed predictions disagree")
    return panel


def seal(run, replay, restricted, out):
    info = d.read(run / "roster.json")
    original = d.read(run / "blind.json")
    if original["commitment"] != info["commitment"] or original["plan"] != d.digest(d.plan()):
        raise ValueError("Different allocation or study")
    answers = predictions(original)
    predicted = run / "predictions.json"
    second = restricted / "limited-predictions.json"
    if d.read(predicted) != answers[0] or d.file_hash(predicted) != d.file_hash(
        replay / "predictions.json"
    ):
        raise ValueError("Independent replay failed")
    if d.read(second) != answers[1] or d.read(restricted / "limited.json") != grader_access.strip(
        original
    ):
        raise ValueError("Restricted replay failed")
    key, pub = alias(original, info["public_commitment"])
    verify_alias(answers, predictions(pub), key)
    if any(name in d.canonical(pub) for name in key):
        raise ValueError("Identifier leak")
    dump(pub, out / "blind.json.gz")
    d.save(out / "plan.json", d.plan())
    receipt = dict(
        canonical_hashes=compute(pub),
        acquisition_file_sha256=dict(
            blinded=d.file_hash(run / "blind.json"),
            predictions=d.file_hash(predicted),
            restricted_predictions=d.file_hash(second),
        ),
    )
    d.save(out / "receipt.json", receipt)
    assert check(out) == pub
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", type=Path, nargs=3, metavar=("RUN", "REPLAY", "RESTRICTED"))
    cli.add_argument("--out", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.prepare:
        print(d.canonical(seal(*args.prepare, args.out)))
    else:
        check(args.out)
        print("The blinded predictions and access checks reproduce.")
