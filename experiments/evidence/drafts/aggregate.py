"""Release text-free counts for reader decisions and summary diagnostics for calculations."""

import csv
import json

import numpy as np

from .. import aggregate, measure, public, run
from . import design as d
from . import metrics
from . import run as acquisition

DEST = d.ROOT / "results"
FAMILIES = aggregate.FAMILIES["test"]
READER_CHOICES = ("right", "rival", "unknown", "invalid")
TOKEN_FIELDS = ("capped", "input_tokens", "output_tokens")
READER_HEADER = (
    "reader",
    "source",
    "condition",
    "family",
    "rotation",
    "block",
    *READER_CHOICES,
    *["other_" + s for s in READER_CHOICES],
    *TOKEN_FIELDS,
)
WRITER_HEADER = (
    "writer",
    "family",
    "block",
    "key",
    "rival",
    "other",
    "no_number",
    *TOKEN_FIELDS,
)
FILES = ("reader_counts.csv.gz", "writer_counts.csv")


def index(group):
    return (
        ("direct", "direct"),
        ("key", "key"),
        *((m, c) for m in d.WRITERS[group] for c in ("matched", "swapped")),
    )


def writer_cells(folder, m):
    arr = np.zeros((24, 2, 7), dtype=np.int64)
    for i, _, nt, no, stop, text in acquisition.records(folder, "write-" + m):
        q = d.panel("write")[i]
        row = arr[i // 16, q.block]
        row[d.last_number(q, text, stop == "stop")] += 1
        row[-2:] += (nt, no)
    return arr


def reader_cells(folder, baseline, m):
    """Every cell contains the same four cases, each with both sufficient facts."""
    conditions = index(m[:2])
    arr = np.zeros((len(conditions), 24, 3, 2, 11), dtype=np.int64)

    def add(k, i, exact, other, capped, nt, no):
        q = d.panel("read")[i]
        row = arr[k, i // 48, q.pos, q.block]
        row[metrics.choice(q, exact)] += 1
        row[4 + metrics.choice(q, other)] += 1
        row[-3:] += (capped, nt, no)

    original = aggregate.read_model(baseline, m)["test"].reshape(-1, 5)
    for i, j in enumerate(d.direct_ids()):
        add(0, i, *original[j])
    for idx, _, nt, no, stop, text in acquisition.records(folder, "read-" + m):
        k, i = divmod(idx, len(d.panel("read")))
        q = d.panel("read")[i]
        exact, other = measure.categories(text, stop == "stop", q.order)
        add(1 + k, i, exact, other, int(stop == "length"), nt, no)
    return dict(zip(conditions, arr, strict=True))


def archive_metadata(folder, baseline, original):
    if json.loads((folder / "drafts-plan.json").read_text()) != d.plan():
        raise ValueError("Wrong calculation plan")
    public.validate_provenance(original)
    old = json.loads((original / "provenance.json").read_text())["models"]
    meta = {j: acquisition.check(folder, j) for j in d.JOBS}
    acquisition.validate(meta)
    refs = {}
    for job, item in meta.items():
        name = job.split("-")[1]
        if name not in refs:
            if run.check(baseline, name) != old[name]:
                raise ValueError("Wrong original output " + name)
            refs[name] = old[name]["sha256"]
        if any(item[field] != old[name][field] for field in run.ENV):
            raise ValueError("Runtime changed across studies")
    return dict(
        plan=run.digest(d.plan()),
        n_new=sum(d.size(j) for j in d.JOBS),
        n_reused=len(refs) * len(d.direct_ids()),
        jobs=meta,
        baseline=refs,
        original_sha256=run.file_hash(original / "provenance.json"),
    )


def export(folder=d.FOLDER, baseline=run.RUNS / run.NAME, original=aggregate.DEST, dest=DEST):
    provenance = archive_metadata(folder, baseline, original)
    dest.mkdir(exist_ok=True, parents=True)
    with aggregate.csv_out(dest / FILES[0], READER_HEADER) as out:
        for group in d.GROUPS:
            for m in d.READERS[group]:
                for (source, condition), cells in reader_cells(folder, baseline, m).items():
                    metrics.rates(cells)
                    for f, p, b in np.ndindex(cells.shape[:-1]):
                        out.writerow((m, source, condition, FAMILIES[f], p, b, *cells[f, p, b]))
    with (dest / FILES[1]).open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(WRITER_HEADER)
        for group in d.GROUPS:
            for m in d.WRITERS[group]:
                values = writer_cells(folder, m)
                for f, b in np.ndindex(values.shape[:-1]):
                    out.writerow((m, FAMILIES[f], b, *values[f, b]))
    provenance["files"] = {k: run.file_hash(dest / k) for k in FILES}
    run.write_json(dest / "provenance.json", provenance)
    print(
        "Verified and aggregated",
        provenance["n_new"],
        "new and",
        provenance["n_reused"],
        "reused responses.",
    )


if __name__ == "__main__":
    export()
