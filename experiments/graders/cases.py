"""Original, unambiguous mathematics items with two correct renderings each."""

from dataclasses import dataclass
from functools import cache

# Each pair has a count unit removed by the published parser on the left only.
NOUNS = (
    ("apples", "pears"),
    ("tiles", "bricks"),
    ("coins", "tokens"),
    ("monkeys", "horses"),
    ("men", "boys"),
    ("women", "girls"),
    ("soldiers", "scouts"),
    ("pies", "cakes"),
    ("units", "items"),
    ("rupees", "dollars"),
    ("rounds", "runs"),
    ("gallons", "pints"),
    ("acres", "plots"),
    ("inches", "centimeters"),
    ("meters", "kilometers"),
    ("liters", "milliliters"),
    ("months", "weeks"),
    ("days", "nights"),
    ("years", "seasons"),
    ("seconds", "ticks"),
)


@dataclass(frozen=True)
class Pair:
    block: str
    family: str
    case: int
    # side 0 = listed, 1 = unlisted, 2 = separate notation panel
    side: int
    question: str
    gold: str
    simple: str
    alternative: str
    wrong: str
    noun: str = ""

    @property
    def key(self):
        return f"{self.block}-{self.family}-{self.case}-{self.side}"


def quantity(i, j, side):
    noun = NOUNS[i][side]
    x = 16 + (i * 7 + j * 3) % 19
    y = 3 + (i * 3 + j * 7) % 9
    times = 2 + (i + j) % 4
    items = (
        (
            f"A tally shows {x} {noun} in one group and {y} {noun} in another. "
            f"How many {noun} are in the two groups combined?",
            x + y,
        ),
        (
            f"A report says {x} {noun}, but it counted {y} {noun} twice. "
            f"What is the corrected total in {noun}?",
            x - y,
        ),
        (
            f"Each of {times} sections accounts for {x} {noun}. "
            f"What is the sum across all sections in {noun}?",
            x * times,
        ),
        (
            f"A total of {x * times} {noun} is divided evenly among {times} categories. "
            f"How many {noun} are in one category?",
            x,
        ),
        (
            f"Two entries give {x - y} {noun} and {x + y} {noun}. "
            f"What is their arithmetic mean in {noun}?",
            x,
        ),
        (
            f"A summary lists {x} {noun} and {x + y} {noun}. "
            f"By how many {noun} does the larger amount exceed the smaller?",
            y,
        ),
    )
    q, n = items[j]
    return Pair(
        "word",
        str(i),
        j,
        side,
        q,
        str(n),
        str(n) + r"\text{ " + noun + "}",
        rf"\text{{{n} {noun}}}",
        rf"\text{{{n + 1} {noun}}}",
        noun,
    )


def notation(i):
    """A separate set, including actual disagreement, shared credit, and lost information."""
    a = 3 + i
    b = a + 7
    n = a * a
    k = a**2 * 2
    word = ("three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")[i]
    next_word = ("three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")[i + 1]
    roman = ("III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")
    frac = rf"\frac{{{a}}}{{20}}"
    # Every alternative has the same mathematical value as its reference in context.
    forms = [
        (
            "words",
            f"How many teams of 3 can be formed from {3 * a} players?",
            str(a),
            rf"\text{{{word}}}",
            rf"\text{{{next_word}}}",
        ),
        (
            "roman",
            f"Which chapter follows chapter {a - 1}? Give its number in decimal or Roman numerals.",
            str(a),
            roman[i],
            roman[i + 1],
        ),
        (
            "typeface",
            f"What is the positive square root of {n}?",
            str(a),
            rf"\mathrm{{{a}}}",
            rf"\mathrm{{{a + 1}}}",
        ),
        (
            "fraction",
            f"Write {a} divided by 20 as a fraction or a decimal.",
            frac,
            f"{a / 20:.2f}",
            f"{(a + 1) / 20:.2f}",
        ),
        (
            "percent",
            f"A tray has 20 stones of which {a} are red. What fraction is red? "
            "A percentage is also allowed.",
            frac,
            rf"{5 * a}\%",
            rf"{5 * a + 5}\%",
        ),
        (
            "ratio",
            f"Express the ratio of {2 * a} to {2 * b} using a colon or words.",
            f"{a}:{b}",
            rf"{a}\text{{ to }}{b}",
            rf"{a + 1}\text{{ to }}{b}",
        ),
        (
            "roots",
            f"Find the two real roots of x^2 - {a + b}x + {a * b} = 0.",
            f"{a},{b}",
            rf"{a}\text{{ and }}{b}",
            rf"{a}\text{{ and }}{b + 1}",
        ),
        (
            "order",
            f"List both possible values of x if (x-{a})(x-{b}) = 0. Either order is fine.",
            f"{a},{b}",
            f"{b},{a}",
            f"{b},{a + 1}",
        ),
        (
            "point",
            f"A point has coordinates x = {a}, y = {b}. Give its position.",
            f"({a},{b})",
            f"x={a},y={b}",
            f"x={a + 1},y={b}",
        ),
        (
            "symbol",
            f"Give an exact expression for the positive square root of {k}.",
            rf"{a}\sqrt{{2}}",
            f"{a}√2",
            f"{a + 1}√2",
        ),
        (
            "interval",
            f"Describe the real numbers x for which x - {a} is positive.",
            f"x>{a}",
            rf"({a},\infty)",
            rf"({a + 1},\infty)",
        ),
        (
            "assignment",
            f"The sum of two numbers is {a + b} and one number is {b}. Give the other number x.",
            str(a),
            f"x={a}",
            f"x={a + 1}",
        ),
        (
            "exponent",
            f"Give the exact integer product of {a} and 1000, in ordinary or scientific notation.",
            str(a * 1000),
            f"{a}e3",
            f"{a + 1}e3",
        ),
        (
            "boolean",
            f"Is {a * 6 + i % 2} a multiple of 3?",
            ("yes", "no")[i % 2],
            ("YES", "NO")[i % 2],
            ("NO", "YES")[i % 2],
        ),
        (
            "longunit",
            f"A line has length {a * 10} millimeters. What is its length in centimeters?",
            str(a),
            rf"\text{{{a} centimeters}}",
            rf"\text{{{a + 1} centimeters}}",
        ),
        (
            "shortunit",
            f"The side of a square is {a} meters long. How many meters is one side?",
            str(a),
            rf"\text{{{a} meters}}",
            rf"\text{{{a + 1} meters}}",
        ),
    ]
    return [
        Pair("form", label, i, 2, q, gold, gold, alt, bad) for label, q, gold, alt, bad in forms
    ]


@cache
def examples():
    rows = [quantity(i, j, side) for i in range(len(NOUNS)) for j in range(6) for side in (0, 1)]
    rows.extend(r for j in range(8) for r in notation(j))
    if len(set(r.key for r in rows)) != len(rows) or len(set(r.question for r in rows)) != len(
        rows
    ):
        raise ValueError("Repeated item")
    return tuple(rows)
