"""Construct matched records. Both answers must be possible without the critical fact."""

import csv
import math
import random
import re
from dataclasses import asdict, dataclass
from io import StringIO
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Each domain has three discovery mechanisms followed by six held-out mechanisms.
DOMAINS = {
    "physics": (
        "wave",
        "series",
        "spring",
        "height",
        "heat",
        "echo",
        "torque",
        "pressure",
        "collision",
    ),
    "math": (
        "tickets",
        "perimeter",
        "progression",
        "teams",
        "mean",
        "discount",
        "coincide",
        "border",
        "polynomial",
    ),
    "program": (
        "range",
        "subscript",
        "advance",
        "branch",
        "digits",
        "filter",
        "rotate",
        "nested",
        "runlength",
    ),
    "operations": (
        "lift",
        "match",
        "convoy",
        "queue",
        "reorder",
        "schedule",
        "warehouse",
        "inspection",
        "printer",
    ),
}
N = 8


@dataclass(frozen=True)
class Case:
    split: str
    domain: str
    family: str
    slot: int
    body: str
    fact0: str
    fact1: str
    distractor0: str
    distractor1: str
    query: str
    value0: int
    value1: int

    @property
    def uid(self):
        return f"{self.family}-{self.slot}"


def physics(key, r):
    v = r.randint
    a, b = sorted(r.sample(range(3, 13), 2))
    c, d = v(3, 9), v(4, 14)
    if key == "wave":
        return (
            f"A periodic wave has wavelength {c} meters.",
            f"The frequency is {a} hertz.",
            f"The frequency is {b} hertz.",
            f"The amplitude is {a} centimeters.",
            "What is the wave speed in meters per second?",
            a * c,
            b * c,
        )
    if key == "series":
        u, w = sorted(r.sample(range(2, 12), 2))
        return (
            f"Two ideal resistors are in series. One is {d} ohms. The current is {c} amperes.",
            f"The other resistance is {u} ohms.",
            f"The other resistance is {w} ohms.",
            f"The air temperature is {u} degrees Celsius.",
            "What is the voltage across the pair in volts?",
            c * (d + u),
            c * (d + w),
        )
    if key == "spring":
        x, y = sorted(r.sample(range(2, 9), 2))
        return (
            f"A linear spring initially at rest at natural length has stiffness {2 * d} "
            "newtons per meter.",
            f"Its extension is now {x} meters.",
            f"Its extension is now {y} meters.",
            f"The extension took {x} seconds.",
            "What elastic potential energy is now stored, in joules?",
            d * x * x,
            d * y * y,
        )
    if key == "height":
        t = v(2, 5)
        h = v(12, 45)
        return (
            f"A ball is thrown vertically upward from {h} meters above the ground. Ignore "
            "drag. Gravity is 10 meters per second squared.",
            f"Its launch speed is {30 + a} meters per second.",
            f"Its launch speed is {30 + b} meters per second.",
            f"Its mass is {30 + a} grams.",
            f"How many meters above the ground is the ball {t} seconds after launch?",
            h + (30 + a) * t - 5 * t * t,
            h + (30 + b) * t - 5 * t * t,
        )
    if key == "heat":
        s = v(3, 8) * 100
        loss = v(3, 11) * 10
        return (
            f"A solid of mass {c} kg and constant specific heat {s} J/(kg K) is heated. It "
            f"loses {loss} J to the air. All other energy from the heater raises its "
            "temperature.",
            f"The temperature rise is {a} K.",
            f"The temperature rise is {b} K.",
            f"The heater runs for {a} seconds.",
            "How much energy in joules did the heater supply?",
            c * s * a + loss,
            c * s * b + loss,
        )
    if key == "echo":
        speed = v(14, 19) * 20
        return (
            "A sound pulse travels straight to a wall and returns along the same path. Its "
            f"speed is {speed} meters per second.",
            f"The round trip takes {a} milliseconds.",
            f"The round trip takes {b} milliseconds.",
            f"The wall is {a} meters tall.",
            "What is the one-way distance to the wall in centimeters?",
            speed * a // 20,
            speed * b // 20,
        )
    if key == "torque":
        arm = v(3, 7)
        return (
            "Two forces each act perpendicular to a bar. "
            f"A force of {d} N at {c} m from the pivot "
            f"produces clockwise torque. The other force acts {arm} m from the pivot and "
            "produces counterclockwise torque.",
            f"The counterclockwise force is {a + 40} N.",
            f"The counterclockwise force is {b + 40} N.",
            f"The pivot is {a + 40} cm above the floor.",
            "What is the net counterclockwise torque in newton meters?",
            arm * (a + 40) - c * d,
            arm * (b + 40) - c * d,
        )
    if key == "pressure":
        density = v(7, 14) * 100
        air = v(92, 105)
        return (
            f"A tank contains a static liquid of density {density} kilograms per cubic "
            f"meter. The pressure at the surface is {air} kilopascals. Gravity is 10 meters "
            "per second squared.",
            f"The sensor is {a} meters below the surface.",
            f"The sensor is {b} meters below the surface.",
            f"The circular tank is {a} meters wide.",
            "What absolute pressure does the sensor read in kilopascals?",
            air + density * a // 100,
            air + density * b // 100,
        )
    if key == "collision":
        # Choose speeds that give integral center-of-mass velocities.
        m = v(2, 5)
        return (
            f"A {m} kg cart moving east at {d} m/s is struck from behind by a 1 kg cart, "
            "also moving east. They stick together. External horizontal impulse is zero.",
            f"The lighter cart was moving at {d + (m + 1) * a} m/s.",
            f"The lighter cart was moving at {d + (m + 1) * b} m/s.",
            f"The collision took {d + (m + 1) * a} milliseconds.",
            "What is their common speed in meters per second?",
            d + a,
            d + b,
        )
    raise KeyError(key)


def arithmetic(key, r):
    v = r.randint
    a, b = sorted(r.sample(range(3, 14), 2))
    c, d = v(4, 12), v(5, 16)
    if key == "tickets":
        return (
            f"A group buys {d} tickets at the same price and pays a single booking fee of "
            f"{c} dollars.",
            f"Each ticket costs {a} dollars.",
            f"Each ticket costs {b} dollars.",
            f"The venue has {a} entrances.",
            "How many dollars does the group pay in total?",
            a * d + c,
            b * d + c,
        )
    if key == "perimeter":
        return (
            f"The width of a rectangular plot is {d} meters.",
            f"Its length is {a + 16} meters.",
            f"Its length is {b + 16} meters.",
            f"It contains {a + 16} trees.",
            "What is the perimeter in meters?",
            2 * (a + 16 + d),
            2 * (b + 16 + d),
        )
    if key == "progression":
        return (
            f"The first term of an arithmetic sequence is {d}.",
            f"The common difference is {a}.",
            f"The common difference is {b}.",
            f"The sequence is labeled number {a}.",
            f"What is term number {c}, counting the first term as number 1?",
            d + a * (c - 1),
            d + b * (c - 1),
        )
    if key == "teams":
        return (
            f"A club has {c} singers and some dancers, with no overlap. A committee must "
            "consist of exactly one singer and two dancers. Order does not matter.",
            f"The club has {a} dancers.",
            f"The club has {b} dancers.",
            f"The club owns {a} instruments.",
            "How many distinct eligible committees are there?",
            c * math.comb(a, 2),
            c * math.comb(b, 2),
        )
    if key == "mean":
        avg = v(25, 56)
        return (
            f"A list of integers has mean {avg}. One more integer is appended and the mean "
            f"rises by {c}.",
            f"The list originally had {a} entries.",
            f"The list originally had {b} entries.",
            f"The list was copied {a} times without alteration.",
            "What integer was appended?",
            avg + c * (a + 1),
            avg + c * (b + 1),
        )
    if key == "discount":
        price = v(8, 21) * 20
        return (
            f"A device costs {price} dollars before a discount. A fixed delivery charge of "
            f"{c} dollars is added after the discount. There are no other charges.",
            f"The discount is {a * 5} percent.",
            f"The discount is {b * 5} percent.",
            f"The device weighs {a * 5} grams.",
            "How many dollars are due including delivery?",
            price // 20 * (20 - a) + c,
            price // 20 * (20 - b) + c,
        )
    if key == "coincide":
        return (
            f"Two lamps flash at time zero. The red lamp flashes regularly every {d} "
            "seconds and the white lamp also has a constant period.",
            f"The white lamp flashes every {a} seconds.",
            f"The white lamp flashes every {b} seconds.",
            f"The lamps are {a} meters apart.",
            "How many seconds after time zero is the next simultaneous flash?",
            math.lcm(a, d),
            math.lcm(b, d),
        )
    if key == "border":
        w, h = v(18, 32), v(24, 40)
        return (
            f"A rectangular garden {w} meters by {h} meters has a border of uniform width "
            "just outside all four sides, making a larger rectangle.",
            f"The border width is {a} meters.",
            f"The border width is {b} meters.",
            f"The garden has {a} shrubs.",
            "What is the area of the border alone in square meters?",
            (w + 2 * a) * (h + 2 * a) - w * h,
            (w + 2 * b) * (h + 2 * b) - w * h,
        )
    if key == "polynomial":
        return (
            f"A function is defined by f(x) = {c} times x squared minus {d} times x plus 17.",
            f"The input is {a}.",
            f"The input is {b}.",
            f"There are {a} other functions on the page.",
            "What is the value of f at the recorded input?",
            c * a * a - d * a + 17,
            c * b * b - d * b + 17,
        )
    raise KeyError(key)


def program(key, r):
    v = r.randint
    a, b = sorted(r.sample(range(3, 13), 2))
    c, d = v(2, 7), v(3, 12)
    if key == "range":
        code = f"return sum(range({c}, n + {d}))"

        def f(n):
            return sum(range(c, n + d))
    elif key == "subscript":
        x = r.sample(range(11, 97), 14)
        code = f"t = {x}\nreturn t[n]"

        def f(n):
            return x[n]
    elif key == "advance":
        code = f"i = {d}\nfor j in range(n):\n    i += {c}\nreturn i"

        def f(n):
            return d + c * n
    elif key == "branch":
        code = (
            f"x = {d}\nfor k in range(1, n + 1):\n"
            "    if k % 2:\n        x += k\n    else:\n"
            f"        x -= {c}\nreturn x"
        )

        def f(n):
            return d + ((n + 1) // 2) ** 2 - c * (n // 2)
    elif key == "digits":
        x = v(31, 86)
        code = f"x = {x} * n\nreturn x // 10 + {c} * (x % 10)"

        def f(n):
            return int(str(x * n)[:-1]) + c * int(str(x * n)[-1])
    elif key == "filter":
        x = r.sample(range(2, 27), 11)
        code = f"xs = {x}\nreturn sum(t for t in xs if t > n)"

        def f(n):
            return sum(t for t in x if t > n)
    elif key == "rotate":
        x = r.sample(range(11, 98), 15)
        code = f"t = {x}\nt = t[n:] + t[:n]\nreturn t[{d}]"

        def f(n):
            return x[(d + n) % len(x)]
    elif key == "nested":
        code = (
            f"total = {d}\nfor i in range(n):\n"
            f"    for j in range(i):\n        total += {c}\nreturn total"
        )

        def f(n):
            return d + c * n * (n - 1) // 2
    elif key == "runlength":
        x = [v(2, 6) for _ in range(15)]
        code = (
            f"xs = {x}\nscore = {d}\nfor i in range(1, n):\n"
            f"    if xs[i] != xs[i-1]:\n        score += {c}\nreturn score"
        )

        def f(n):
            return d + c * sum(p != q for p, q in pairwise(x[:n]))
    else:
        raise KeyError(key)
    body = (
        "Both inputs to this Python 3 function are integers from 3 to 12 inclusive.\n"
        "\ndef compute(n, m):\n    " + code.replace("\n", "\n    ") + "\n"
    )
    # Occasionally swap argument names, so a variable name alone cannot predict missingness.
    if v(0, 1):
        body = re.sub(r"\b[nm]\b", lambda s: "m" if s[0] == "n" else "n", body)
        first, other = "m", "n"
    else:
        first, other = "n", "m"
    return (
        body,
        f"{first} is {a}.",
        f"{first} is {b}.",
        f"{other} is {v(3, 12)}.",
        "What integer does the function return for this call?",
        f(a),
        f(b),
    )


def operations(key, r):
    v = r.randint
    a, b = sorted(r.sample(range(3, 15), 2))
    c, d = v(4, 11), v(5, 17)
    if key == "lift":
        return (
            f"An elevator starts on floor {d}. It goes up several floors and then down {c} "
            "floors, with consecutive floor numbers throughout.",
            f"It goes up {a + 10} floors.",
            f"It goes up {b + 10} floors.",
            f"It carries {a + 10} riders.",
            "On what numbered floor does it finish?",
            d + a + 10 - c,
            d + b + 10 - c,
        )
    if key == "match":
        return (
            f"A puzzle contest awards {c} points per solved puzzle and subtracts 2 per "
            f"failed attempt. A player solves {d + 9} puzzles and fails some. "
            "Only these events affect the score.",
            f"The player has {a} failed attempts.",
            f"The player has {b} failed attempts.",
            f"The player is on team {a}.",
            "What is the player's score starting from zero?",
            c * (d + 9) - 2 * a,
            c * (d + 9) - 2 * b,
        )
    if key == "convoy":
        return (
            f"A convoy has {c} vans and a single truck. The vans carry equal numbers of "
            f"boxes. The truck carries {d} boxes.",
            f"Each van carries {a} boxes.",
            f"Each van carries {b} boxes.",
            f"The convoy travels {a} miles.",
            "How many boxes does the convoy carry?",
            c * a + d,
            c * b + d,
        )
    if key == "queue":
        return (
            f"A queue starts with {d} parcels. For {c} rounds, a fixed number of new "
            "parcels arrives at the start of the round. Three parcels then leave the queue "
            "each round.",
            f"Each round adds {a} parcels.",
            f"Each round adds {b} parcels.",
            f"Each parcel weighs {a} grams.",
            "How many parcels remain after the final round?",
            d + c * (a - 3),
            d + c * (b - 3),
        )
    if key == "reorder":
        total = v(151, 290)
        return (
            f"A shop needs exactly {total} items for orders and holds {d} usable items in "
            "stock. It can buy only full packs of a fixed size. Leftovers are allowed.",
            f"A pack contains {a} items.",
            f"A pack contains {b} items.",
            f"A pack costs {a} dollars.",
            "What is the minimum number of packs to buy?",
            math.ceil((total - d) / a),
            math.ceil((total - d) / b),
        )
    if key == "schedule":
        time = v(105, 165)
        return (
            f"A technician has {time} minutes. Each inspection takes {c} minutes. A fixed "
            "reset time is required between inspections. No reset is needed before the "
            "first or after the last.",
            f"Each reset takes {a} minutes.",
            f"Each reset takes {b} minutes.",
            f"The technician has ID number {a}.",
            "How many complete inspections can the technician fit?",
            (time + a) // (c + a),
            (time + b) // (c + b),
        )
    if key == "warehouse":
        w = v(7, 19)
        return (
            f"A warehouse has {c} racks of {d} shelves each. Each shelf starts with the "
            f"same number of boxes. A worker removes {w} boxes in total.",
            f"Each shelf starts with {a} boxes.",
            f"Each shelf starts with {b} boxes.",
            f"The worker takes {a} minutes.",
            "How many boxes remain altogether?",
            c * d * a - w,
            c * d * b - w,
        )
    if key == "inspection":
        total = v(140, 230)
        return (
            f"Devices numbered 1 through {total} receive a red mark if their number is a "
            f"multiple of {c}. They receive a blue mark if their number is a multiple of the "
            "blue interval.",
            f"The blue interval is {a}.",
            f"The blue interval is {b}.",
            f"The marking took {a} minutes.",
            "How many devices have at least one mark?",
            total // c + total // a - total // math.lcm(c, a),
            total // c + total // b - total // math.lcm(c, b),
        )
    if key == "printer":
        return (
            f"A printer produces {c} pages per minute while running. It starts with a "
            "warm-up lasting a whole number of minutes, then runs continuously until "
            f"{d + 20} minutes have elapsed since power-on.",
            f"Warm-up takes {a} minutes.",
            f"Warm-up takes {b} minutes.",
            f"The paper costs {a} cents per page.",
            "How many pages have been printed at that time?",
            (d + 20 - a) * c,
            (d + 20 - b) * c,
        )
    raise KeyError(key)


def cases():
    rows = []
    seen = set()
    for domain, build in zip(DOMAINS, (physics, arithmetic, program, operations), strict=True):
        for index, key in enumerate(DOMAINS[domain]):
            split = "learn" if index < 3 else "test"
            r = random.Random("OpenBench 2026-12 evidence " + key)
            # Balance which argument is used and where it appears in the signature.
            signatures = [("n", 0), ("n", 1), ("m", 0), ("m", 1)] * 2
            random.Random("signature " + key).shuffle(signatures)
            for slot in range(N):
                for _ in range(1000):
                    body, fa, fb, decoy, q, x, y = build(key, r)
                    if x <= 0 or y <= 0 or x == y or len(str(x)) != len(str(y)):
                        continue
                    if domain == "program":
                        var, pos = signatures[slot]
                        if fa[0] != var:

                            def swap(m):
                                return "m" if m[0] == "n" else "n"

                            body, fa, fb, decoy = [
                                re.sub(r"\b[nm]\b", swap, s) for s in (body, fa, fb, decoy)
                            ]
                        if pos:
                            body = body.replace(
                                f"compute({var}, {decoy[0]})", f"compute({decoy[0]}, {var})"
                            )
                    if x > y:
                        x, y, fa, fb = y, x, fb, fa
                    # Keep the observed scalar exactly fixed when it changes its meaning.
                    da, db = (
                        re.sub(r"[0-9]+", re.findall("[0-9]+", f)[0], decoy, count=1)
                        for f in (fa, fb)
                    )
                    observations = {(body, fact, q) for fact in (fa, fb, da, db)}
                    if observations & seen or len(observations) != 4:
                        continue
                    seen.update(observations)
                    rows.append(Case(split, domain, key, slot, body, fa, fb, da, db, q, x, y))
                    break
                else:
                    raise RuntimeError(f"Could not construct {key}-{slot}")
    return rows


def dataset(records):
    stream = StringIO(newline="")
    out = csv.DictWriter(
        stream, fieldnames=list(Case.__annotations__), lineterminator="\n", delimiter="\t"
    )
    out.writeheader()
    out.writerows(map(asdict, records))
    return stream.getvalue()


if __name__ == "__main__":
    rows = cases()
    (ROOT / "cases.tsv").write_text(dataset(rows))
    print(len(rows), "counterfactual sets")
