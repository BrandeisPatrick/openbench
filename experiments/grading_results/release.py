"""After unblinding, export a numeric dataset with public aliases. No raw prompts or replies."""

import argparse
import math
from pathlib import Path

from ..factorial import design as d
from ..factorial import inputs, mask
from . import margin, observations, opportunities, outcomes, seal


def export_fits(run, key):
    support = d.read(run / "training_support.json")
    digest = d.file_hash(run / "grades/train.jsonl")
    if support["shared_bank"] != digest or support["groups"] != 512:
        raise ValueError("Unexpected candidate bank")
    fields = ("steps", "order", "loss_norm", "strict_margin_mean", "witness_pairs", "parameters")
    runtimes = {}
    for name in ("train", *d.CHECKS, *key):
        for graded in (False, True):
            folder = inputs.rowpath(run, name, graded)
            side = d.read(inputs.metadata(folder))
            if side["count"] != len(d.schedule(name if name not in key else "model")):
                raise ValueError("Incorrect row count")
            info = dict(
                python=side["python"],
                gpu=side["runtime"]["gpu"],
                libraries=side["runtime"]["libraries"],
            )
            section = "judge" if graded else "generator"
            if runtimes.setdefault(section, info) != info:
                raise ValueError("Multiple environments")
    fits = {}
    weight_ids = set()
    for k, v in key.items():
        path = run / "adapters" / k
        fit = d.read(run / "fits" / (k + ".json"))
        generated = d.read(inputs.metadata(inputs.rowpath(run, k)))
        if fit["id"] != k or fit["source"] != digest or fit["plan"] != d.digest(d.plan()):
            raise ValueError("Wrong optimizer record")
        expected = fit["weights"]
        if (
            set(expected) != {"adapter_config.json", "adapter_model.safetensors"}
            or expected != generated["adapter"]
        ):
            raise ValueError("Wrong generation adapter")
        if any(d.file_hash(path / f) != h for f, h in expected.items()):
            raise ValueError("Saved weight mismatch")
        weight_ids.add(expected["adapter_model.safetensors"])
        fits[v] = {f: fit[f] for f in fields}
    if len(weight_ids) != 12:
        raise ValueError("Duplicate trained weights")
    return dict(runtime=runtimes, active=support["active"], fits=fits)


def check_fits(fit, labels, bank):
    if set(fit["fits"]) != {r["id"] for r in labels}:
        raise ValueError("Mismatch in fit records")
    if fit["active"] != {k: v["active"] for k, v in bank["rules"].items()}:
        raise ValueError("Inconsistent informative prompt counts")
    orders = {}
    logs = []
    for x in labels:
        name = x["id"]
        r = fit["fits"][name]
        if (
            orders.setdefault(x["seed"], r["order"]) != r["order"]
            or r["steps"] != 128
            or len(r["loss_norm"]) != 128
            or r["parameters"] <= 0
        ):
            raise ValueError("Training order or length changed")
        if any(
            not (math.isfinite(loss) and math.isfinite(norm) and norm >= 0)
            for loss, norm in r["loss_norm"]
        ):
            raise ValueError("Bad trace")
        if (r["witness_pairs"] > 0) != (r["strict_margin_mean"] is not None):
            raise ValueError("Invalid strict margin")
        logs.append(
            dict(
                id=name,
                method=x["method"],
                rule=x["rule"],
                seed=x["seed"],
                updates=r["steps"],
                parameters=r["parameters"],
                witness_pairs=r["witness_pairs"],
                strict_margin_mean=r["strict_margin_mean"],
                min_norm=min(row[1] for row in r["loss_norm"]),
                max_norm=max(row[1] for row in r["loss_norm"]),
            )
        )
    if len(set(orders.values())) != 2:
        raise ValueError("Missing training-order change")
    return logs


def compute(folder=seal.ROOT):
    panel = seal.check(folder)
    labels = d.read(folder / "labels.json")
    full, limited = seal.predictions(panel)
    official, scores, calls = outcomes.all_calls(panel, full, limited, labels)
    training = observations.replay(seal.load(folder / "observations.json.gz"), panel)
    fits = check_fits(d.read(folder / "fits.json"), labels, training)
    summary = outcomes.table_summary(scores)
    outcomes.consistency_check(calls, summary)
    profiles, signs = outcomes.panel_values(panel, full, labels)
    cutoffs, zero = margin.details(folder)
    artifacts = dict(
        training=training,
        margin_checks=cutoffs,
        opportunities=opportunities.verify(folder, training),
        zero_cutoff_inputs=zero,
        summary=summary,
        decisions=calls,
        profiles=profiles,
        interactions=signs,
        fit_checks=fits,
        template_sensitivity=outcomes.omit_template(panel),
        paired_effects=outcomes.paired_effects(panel, labels),
        scores=dict(
            grading=scores, analysis=official["analysis"], directions=official["interaction_screen"]
        ),
    )
    return artifacts


def write_outputs(artifacts, folder, write):
    for name, data in artifacts.items():
        if isinstance(data, list):
            path = folder / (name + ".csv")
            text = outcomes.csv_text(data)
        else:
            path = folder / (name + ".json")
            text = d.canonical(data) + "\n"
        if write and not path.exists():
            path.write_text(text, encoding="utf-8")
        if path.read_bytes() != text.encode():
            raise ValueError("Unexpected output for " + name)


def publish(run, folder):
    # Both records must already exist. Do not open a target if the release prerequisites fail.
    panel = seal.check(folder)
    report = d.read(run / "report.json")
    private_pred = d.read(run / "predictions.json")
    receipt = d.read(folder / "receipt.json")
    if (
        report["predictions_hash"] != d.digest(private_pred)
        or d.file_hash(run / "predictions.json")
        != receipt["acquisition_file_sha256"]["predictions"]
    ):
        raise ValueError("The acquisition record is unverified")
    labels = mask.release_rows(mask.assignments(run), d.read(run / "private/salt.json"))
    outcomes.truth_checks(panel, labels)
    names = mask.names(mask.roster(run), d.read(run / "calibration.json"))
    d.save(folder / "labels.json", labels)
    d.save(folder / "fits.json", export_fits(run, names))
    seal.dump(observations.export(run, names), folder / "observations.json.gz")
    artifacts = compute(folder)
    if any(artifacts["scores"]["grading"][k] != v for k, v in report["grading"].items()):
        raise ValueError("Score changed in public replay")
    if report["analysis"] != artifacts["scores"]["analysis"]:
        raise ValueError("Joint label comparison changed")
    write_outputs(artifacts, folder, True)
    return artifacts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", type=Path)
    cli.add_argument("--folder", type=Path, default=seal.ROOT)
    args = cli.parse_args()
    if args.release:
        publish(args.release, args.folder)
    artifacts = compute(args.folder)
    write_outputs(artifacts, args.folder, False)
    print(
        "Verified",
        len(artifacts["fit_checks"]),
        "fits and",
        len(artifacts["decisions"]),
        "audit decisions including controls and diagnostics",
    )
    print(outcomes.csv_text(artifacts["summary"]), end="")


if __name__ == "__main__":
    main()
