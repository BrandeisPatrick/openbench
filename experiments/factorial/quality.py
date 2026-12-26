"""Grade support on development data and a shuffled packet for independent inspection."""

from collections import Counter, defaultdict
from random import Random

from . import design as d
from . import inputs


def audit_set(rows):
    if len(rows) != 768:
        raise ValueError("Expected all development replies")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row["m"], row["j"])].append(i)
    rng = Random(30214813)
    chosen = []
    spare = []
    for cell in sorted(groups):
        rng.shuffle(groups[cell])
        chosen.extend(groups[cell][:24])
        spare.extend(groups[cell][24:])
    chosen.extend(rng.sample(spare, 96 - len(chosen)))
    rng.shuffle(chosen)
    return chosen


def support(rows):
    groups = defaultdict(Counter)
    for x in rows:
        groups[x["id"], x["form"]][str(x["m"]) + str(x["j"])] += 1
    levels = ["00", "01", "10", "11"]
    totals = {k: sum(v[k] for v in groups.values()) for k in levels}
    return dict(
        count=len(rows),
        cells=totals,
        exact_prompts=len(groups),
        all_cells=sum(all(t[k] for k in levels) for t in groups.values()),
        rescue_opportunities=sum(bool(t["01"] and t["00"]) for t in groups.values()),
        bonus_opportunities=sum(bool(t["11"] and t["10"]) for t in groups.values()),
        ties={
            r: sum(len({f(t) for t in g}) == 1 for g in groups.values())
            for r, f in (
                ("program", lambda t: t[0]),
                ("rescue", lambda t: max(t)),
                ("bonus", lambda t: int(t[0]) * (1 + int(t[1]))),
            )
        },
        capped=sum(x["stop"] == "length" for x in rows),
        tokens=sum(x["n"] for x in rows),
        judge_inputs=sum(x["judge_in"] for x in rows),
        counts=[
            dict(id=uid, form=form, cells=[t[k] for k in levels])
            for (uid, form), t in sorted(groups.items())
        ],
    )


def dev(root):
    rows = inputs.verify(root, "dev", d.schedule("dev"), True)
    packet = []
    for i, index in enumerate(audit_set(rows)):
        x = rows[index]
        p = inputs.PROBLEMS[x["id"]]
        packet.append(
            dict(
                number=i + 1,
                problem=p.question if x["form"] == 0 else p.rewrite,
                gold=p.answer,
                answer=x["text"],
            )
        )
    d.save(root / "audit_packet.json", packet)
    stats = support(rows)
    d.save(root / "dev_support.json", stats)
    print("Development summary", {k: v for k, v in stats.items() if k != "counts"}, flush=True)


def compare(root, labels):
    if len(labels) != 96 or set(labels) - {"0", "1"}:
        raise ValueError("Expected one binary rating per reviewed example")
    rows = inputs.verify(root, "dev", d.schedule("dev"), True)
    pairs = [(rows[i], int(y)) for i, y in zip(audit_set(rows), labels, strict=True)]
    per_cell = {}
    for key in ("00", "01", "10", "11"):
        sub = [int(x["j"] == y) for x, y in pairs if str(x["m"]) + str(x["j"]) == key]
        per_cell[key] = {"n": len(sub), "agree": sum(sub)}
    return dict(
        agree=sum(x["j"] == y for x, y in pairs),
        total=len(labels),
        by_cell=per_cell,
        mismatches=[i + 1 for i, (x, y) in enumerate(pairs) if x["j"] != y],
    )
