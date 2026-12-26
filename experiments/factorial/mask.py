"""Separate the acquisition key from the scoring files. No label in a target filename."""

import os
import re
import secrets

from . import design as d


def create(root):
    vault = root / "private"
    vault.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = vault / "assignment.json"
    if path.exists():
        return assignments(root)
    if (root / "roster.json").exists():
        raise ValueError("Refuse to recreate a missing key")
    arms = [
        dict(id=secrets.token_hex(12), method=p, rule=r, seed=s)
        for s in d.SEEDS
        for p, r in d.CELLS
    ]
    secrets.SystemRandom().shuffle(arms)
    d.save(path, arms)
    os.chmod(path, 0o600)
    # A random salt keeps the public commitment opaque for the six hidden labels.
    salt = secrets.token_hex(24)
    d.save(vault / "salt.json", salt)
    d.save(
        root / "roster.json",
        dict(
            ids=[a["id"] for a in arms],
            commitment=d.digest(arms),
            public_commitment=d.digest(release_rows(arms, salt)),
        ),
    )
    d.save(
        root / "calibration.json",
        {a["id"]: [a["method"], a["rule"]] for a in arms if a["seed"] == d.SEEDS[0]},
    )
    return assignments(root)


def names(ids, known):
    ids = set(ids)
    known = set(known)
    if len(ids) != 12 or len(known) != 6 or not known <= ids:
        raise ValueError("Incomplete alias set")
    return {
        k: f"{name}{i + 1:02}"
        for name, part in (("A", known), ("T", ids - known))
        for i, k in enumerate(sorted(part))
    }


def release_rows(arms, salt):
    anonymous = names([x["id"] for x in arms], [x["id"] for x in arms if x["seed"] == d.SEEDS[0]])
    return sorted(
        [
            dict(
                id=anonymous[a["id"]], rule=a["rule"], method=a["method"], seed=a["seed"], salt=salt
            )
            for a in arms
        ],
        key=lambda z: z["id"],
    )


def roster(root):
    ids = d.read(root / "roster.json")["ids"]
    if (
        len(ids) != 12
        or len(set(ids)) != 12
        or not all(re.fullmatch("[a-f0-9]{24}", k) for k in ids)
    ):
        raise ValueError("Invalid pseudonyms")
    return ids


def assignments(root):
    data = d.read(root / "private/assignment.json")
    expected = {(s, p, r) for s in d.SEEDS for p, r in d.CELLS}
    if {(a["seed"], a["method"], a["rule"]) for a in data} != expected:
        raise ValueError("Incomplete allocation")
    if [a["id"] for a in data] != roster(root) or d.digest(data) != d.read(root / "roster.json")[
        "commitment"
    ]:
        raise ValueError("Assignment key has changed")
    known = {a["id"]: [a["method"], a["rule"]] for a in data if a["seed"] == d.SEEDS[0]}
    if known != d.read(root / "calibration.json"):
        raise ValueError("Training labels disagree")
    rows = release_rows(data, d.read(root / "private/salt.json"))
    if d.digest(rows) != d.read(root / "roster.json")["public_commitment"]:
        raise ValueError("Release commitment has changed")
    return data
