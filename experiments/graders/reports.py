"""Public reproducibility boundary. No model weights, private archives or network calls."""

from . import data, design, invariance, matching, mentions, opus, selection, switches, transfer

FROZEN = "50c598c958dd8cf0dada9d5b590678d5a0c24d63a0d08845edbb20e15ce81dfa"
HASHES = {
    "archive.json": "a4ae1cca8a5393df4abb7eebc989f45547f6bf4c5e06e65aa0e6e0a52fddbd0b",
    "key_formats.csv": "2fdb3d3802e098740de57df0e8fd0ea419690faa02ac8bf1ea383e2ef64db916",
    "printed.csv": "b365c497a24bc1c7bf4170d469b0c215475e3c045f9804268b6c4254d0bea75d",
}


def derive():
    for name, expected in HASHES.items():
        if design.file_hash(design.ROOT / name) != expected:
            raise ValueError("Changed input " + name)
    if design.summary()["sha256"] != FROZEN:
        raise ValueError("Acquisition plan changed")
    a = data.panels()["two"]
    if any("x" in k[2] and "x" not in k[0] + k[1] for k in a):
        raise ValueError("Missing reparse on complete original pair")
    tables = {
        "coverage.csv": data.coverage(),
        "published.csv": data.published(),
        "items.csv": data.items(),
    }
    for f in (
        selection.reports,
        transfer.reports,
        switches.reports,
        opus.reports,
        mentions.reports,
        invariance.reports,
        matching.reports,
    ):
        chunk = f()
        if set(tables) & set(chunk):
            raise ValueError("Duplicate table")
        tables.update(chunk)
    return dict(sorted(tables.items()))


def verify(base=data.OUT):
    tables = derive()
    if {p.name for p in base.glob("*.csv")} != set(tables):
        raise ValueError("Missing or extra output")
    for name, raw in tables.items():
        if (base / name).read_bytes() != raw:
            raise ValueError("Changed table " + name)
    return len(tables)


def generate(folder):
    tables = derive()
    folder.mkdir(parents=True, exist_ok=False)
    for name, body in tables.items():
        with (folder / name).open("xb") as f:
            f.write(body)
    return len(tables)
