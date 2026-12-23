"""Reconstruct printed curves and separate output ordering from reward inversion."""

from fractions import Fraction as F

from . import filters, records, utility


def panels():
    data = records.observed()
    grid = []
    for key, section in records.GRID.items():
        values = []
        for i, _ in enumerate(section):
            row, residual = records.fit(key, i)
            if not row.corners:
                raise ValueError("No line fits the printed rewards at their precision")
            # Keep the prespecified line, even if a least squares fit deviates a
            # fraction more than half a printed unit. Check any feasible line as well.
            center = [sum(c) / len(c) for c in zip(*row.corners, strict=True)]
            values.append(row)
            grid.append(
                dict(
                    panel=key,
                    price=records.RISK[i],
                    correct=float(row.c),
                    wrong=float(row.w),
                    abstain=float(row.a),
                    max_rounding_units=float(max(residual)),
                    in_cell=int(max(residual) <= 1),
                    feasible_correct=str(center[0]),
                    feasible_wrong=str(center[1]),
                    residuals=" ".join(str(r) for r in residual),
                )
            )
        data[key] = values
    return data, grid


def rates(panels):
    for key, values in panels.items():
        for j, x in enumerate(values):
            yield dict(
                panel=key,
                price=records.RISK[j],
                correct=float(x.c),
                wrong=float(x.w),
                residual=float(x.a),
                stated="" if x.printed is None else float(x.printed),
                delta="" if x.printed is None else float(x.a - x.printed),
                low=float(x.abstention_bounds[0]),
                high=float(x.abstention_bounds[1]),
            )


def checks(panels):
    blocks = []
    integer = []
    summary = []
    for key, menu in panels.items():
        for kind in ("rates", "display"):
            if kind == "rates":
                points = filters.parts(key, menu)
            elif key in records.GRID:
                continue
            else:
                points, w = filters.construct(key, menu)
                integer.extend(w)
            u = [F(x["correct"]) / (F(x["correct"]) + F(x["wrong"])) for x in points]
            basis = (
                menu
                if kind == "rates"
                else [
                    records.Rate(*filters.replay(points, records.RISK[i]), v.corners)
                    for i, v in enumerate(menu)
                ]
            )
            optimum = all(utility.regret(basis, i, records.RISK[i]) == 0 for i in range(len(basis)))
            if optimum != all(r["calibrated_possible"] for r in points):
                raise ValueError("Bayes and menu tests differ")
            summary.append(
                dict(
                    panel=key,
                    mode=kind,
                    n=len(menu),
                    blocks=len(points),
                    nested=int(filters.monotone(menu)),
                    robust_nested=int(filters.certified(menu)),
                    nondecreasing_accuracy=int(u == sorted(u)),
                    calibrated_blocks=sum(v["calibrated_possible"] for v in points),
                    optimal_all=int(optimum),
                )
            )
            blocks.extend(dict(mode=kind, **b) for b in points)
    return blocks, integer, summary
