"""Change only the position of the intermediate checkpoint in Pythia pretraining."""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from itertools import product
from pathlib import Path

import numpy as np

from experiments.alignment.data import encode
from experiments.identify import design as spec
from experiments.identify import records

from . import data as d
from . import grades
from .statistics import numbers

PIN = "a19eecb807ec2c79a39ebf18108816e6ffffc1d5"
SOURCE = "https://github.com/EleutherAI/pythia/tree/" + PIN + "/evals/pythia-v1"
SIZES = ("70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b")
TASKS = (
    "arc_challenge",
    "arc_easy",
    "lambada_openai",
    "logiqa",
    "piqa",
    "sciq",
    "winogrande",
    "wsc",
)
STEPS = tuple(range(3000, 143001, 10000))
ARMS = ("pile", "deduped")
COUNTS = (0, 5)
FILE = "pythia_rates.csv"
META = "pretraining_inputs.json"
HEADER = ("size", "corpus", "shots", "step", *TASKS)
SCORES = ("AB", "BC", "AC", "gap", "turn")
# Hash of the ordered list of relative filenames and source file digests.
FINGERPRINT = "ec40042c8475dd04495beeab9e07f96f752f8ae154398bb13e315c6bf173c945"


def conditions():
    return product(SIZES, ARMS, COUNTS)


def metadata(blob):
    return {
        "source": SOURCE,
        "sha256_manifest": FINGERPRINT,
        "source_files": len(SIZES) * len(ARMS) * len(COUNTS) * len(STEPS),
        "credit": "EleutherAI, Pythia v1, Biderman et al. (2023). "
        "Rearranged task accuracy values at 15 snapshots. Apache 2.0, "
        "https://github.com/EleutherAI/pythia/blob/" + PIN + "/LICENSE",
        "rates": hashlib.sha256(blob).hexdigest(),
    }


def read_archive(path):
    """Read data only. Restrict to the two original corpus conditions in v1."""
    models = {
        s + ("-deduped" if c == "deduped" else "-bf16" if s == "1b" else ""): (s, c)
        for s, c in product(SIZES, ARMS)
    }
    entries = {}
    source = {}
    with tarfile.open(path, "r|gz") as archive:
        for obj in archive:
            if not obj.isfile():
                continue
            rel = obj.name.partition("/")[2]
            parts = re.fullmatch(
                r"evals/pythia-v1/pythia-([^/]+)/(zero|five)-shot/[^/]+_step([0-9]+)\.json", rel
            )
            if not parts or parts[1] not in models or int(parts[3]) not in STEPS:
                continue
            shots = 0 if parts[2] == "zero" else 5
            key = (*models[parts[1]], shots, int(parts[3]))
            blob = archive.extractfile(obj).read()
            record = json.loads(blob)
            if key in entries or record["config"]["num_fewshot"] != shots:
                raise ValueError("Duplicate or misassigned evaluation")
            source[rel] = hashlib.sha256(blob).hexdigest()
            entries[key] = [record["results"][t]["acc"] for t in TASKS]
    if set(entries) != {(*k, z) for k in conditions() for z in STEPS}:
        raise ValueError("Incomplete pretraining panel")
    fingerprint = hashlib.sha256(encode(("path", "sha256"), sorted(source.items()))).hexdigest()
    return entries, fingerprint


def export(archive, folder):
    data, signature = read_archive(archive)
    if signature != FINGERPRINT:
        raise ValueError("Different source files")
    blob = encode(HEADER, ((*k, step, *data[(*k, step)]) for k in conditions() for step in STEPS))
    folder.mkdir(parents=True, exist_ok=True)
    for file, b in [
        (FILE, blob),
        (META, (json.dumps(metadata(blob), sort_keys=True, indent=2) + "\n").encode()),
    ]:
        with (folder / file).open("xb") as f:
            f.write(b)


def read(folder):
    blob = (folder / FILE).read_bytes()
    if metadata(blob) != json.loads((folder / META).read_text()):
        raise ValueError("Changed pretraining inputs")
    rows = csv.reader(io.StringIO(blob.decode("ascii")))
    if tuple(next(rows)) != HEADER:
        raise ValueError("Task roster")
    data = {}
    for k in conditions():
        rates = {}
        for step in STEPS:
            row = next(rows)
            if row[:4] != list(map(str, (*k, step))) or len(row) != len(HEADER):
                raise ValueError("Checkpoint order")
            rates[step] = np.array(row[4:], dtype=float)
            if not ((rates[step] >= 0) & (rates[step] <= 1)).all():
                raise ValueError("Invalid rate")
        data[k] = rates
    if next(rows, None) is not None:
        raise ValueError("Unexpected snapshots")
    return data


def profile(x, y, z):
    """All three distances on empirical task means. This is a descriptive measure."""
    a, b, c = (100 * np.square(i - j).mean() for i, j in [(x, y), (y, z), (x, z)])
    return (a, b, c, a - b, (a + b - c) / 2)


def cases(folder):
    for key, rates in read(folder).items():
        for a in (23000, 13000, 3000):
            for offset in (40000, 60000, 80000):
                b, c = a + offset, a + 120000
                yield (*key, a, b, c, *numbers(profile(rates[a], rates[b], rates[c])))


def controls():
    names, data = records.read_grades(spec.RESULTS / records.RAW)
    for size in spec.SIZES:
        indices = [names.index(spec.model(size, r)) for r in grades.NAMES]
        for i, cap in enumerate(spec.CAPS):
            means = np.array(
                [data[k][:, i, 0][:, indices].mean(0) / m for k, (_, m) in spec.SUITES.items()]
            ).T
            for recipe, (a, b, c) in d.RECIPES.items():
                yield (size, cap, recipe, *numbers(profile(means[a], means[b], means[c])))


def tables(folder):
    return {
        "pretraining.csv": encode(
            ("size", "corpus", "shots", "start", "middle", "end", *SCORES), cases(folder)
        ),
        "task_means.csv": encode(("size", "cap", "path", *SCORES), controls()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.archive, args.folder)
