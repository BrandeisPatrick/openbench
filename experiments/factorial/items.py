"""Procedural integer problems. All variants of a story stay in one split."""

from dataclasses import dataclass
from functools import cache
from random import Random

TOPICS = ("counts", "rates", "geometry", "records")
# Four training families per topic with 32 instances each. Held-out families
# use three sets of values per story. The final four are for replication only.
SPLITS = {"train": (0, 4, 32), "dev": (4, 6, 3), "test": (6, 10, 3), "reserve": (10, 14, 3)}
SEED = 26122617


@dataclass(frozen=True)
class Item:
    uid: str
    topic: str
    family: str
    steps: int
    answer: int
    question: str
    rewrite: str

    def prompt(self, form):
        if form not in (0, 1):
            raise ValueError("Unknown form")
        if form == 0:
            return (
                self.question + "\nGive your answer as an integer. A short calculation is welcome. "
                r"You may use a final line or a LaTeX box (\boxed{...})."
            )
        return (
            "Find the whole-number answer. You can include brief working. "
            "Either a separate final line or a boxed result is fine.\n" + self.rewrite
        )


def counts(a, b, c, d):
    return [
        (
            f"There are {a} trays of {b} glass slides. If {c} slides break, how many remain?",
            a * b - c,
            2,
        ),
        (
            (
                f"The first rack has {a} vials. A second has {c} more than the first. How many "
                "in both?"
            ),
            2 * a + c,
            2,
        ),
        (
            (
                f"A lab has {a * b + c} probes. Each bag takes {b}. How many completely full "
                "bags can it make?"
            ),
            (a * b + c) // b,
            1,
        ),
        (
            (
                f"Each of {b} teams has {a} tiles and receives {d} extra tiles. They use {c} "
                "tiles in total. How many tiles remain?"
            ),
            (a + d) * b - c,
            3,
        ),
        (
            (
                f"A field station needs {a * b + c} cells in total. Packs hold {b}. What is the "
                "minimum number of packs needed?"
            ),
            (a * b + c + b - 1) // b,
            1,
            (
                f"A pack contains {b} cells. How many whole packs cover a requirement of "
                f"{a * b + c} cells?"
            ),
        ),
        (
            (
                f"{a} trays have {b} samples each. We discard {c} trays and distribute the rest "
                f"equally among {d} teams. How many samples per team, ignoring leftovers?"
            ),
            (a - c) * b // d,
            3,
            (
                f"Out of {a} trays of {b} samples, {c} are discarded. How many samples can each "
                f"of {d} teams take if all take the same maximum number?"
            ),
        ),
        (
            (
                f"A rover carries {a * b + c} bolts and installs as many full sets of {b} as "
                "possible. How many bolts are left loose?"
            ),
            (a * b + c) % b,
            1,
            (
                f"How many of {a * b + c} bolts remain after making the maximum number of "
                f"complete groups of {b}?"
            ),
        ),
        (
            (
                f"Each of {a} stations has {b} active channels and {c} spares. How many channels "
                "are installed in total?"
            ),
            a * (b + c),
            2,
            f"Count all channels in {a} stations, each fitted with {b} in use and {c} in reserve.",
        ),
        (
            (
                f"A team needs {a * b + d} screws and owns {c} loose screws. Boxes hold {b} "
                "screws. How many more boxes must it open at minimum?"
            ),
            (a * b + d - c + b - 1) // b,
            3,
            (
                f"Find the least number of {b}-screw boxes to supplement {c} loose screws for a "
                f"job needing {a * b + d} screws."
            ),
        ),
        (
            (
                f"A rack has {a} rows of {b} slots. In each row {c} slots are blocked. After {d} "
                "more free slots are filled across the whole rack, how many are free?"
            ),
            a * (b - c) - d,
            3,
            (
                f"In each of {a} rows, {c} of {b} slots are blocked. Across all rows {d} "
                "additional slots become occupied. Count empty unblocked slots."
            ),
        ),
        (
            (
                f"{a * b} sterile tubes are split evenly into {a} sets. How many tubes are in "
                f"{c} sets?"
            ),
            b * c,
            2,
            (
                f"If {a} equal sets contain {a * b} tubes in total, how many do {c} such sets "
                "contain?"
            ),
        ),
        (
            (
                f"There are {a} jars, each with {b} beads. An assistant moves {c} beads from one "
                "jar to another. How many beads are now in all jars combined?"
            ),
            a * b,
            1,
            (
                f"Across {a} jars of {b} beads, {c} beads are moved between jars. What is the "
                "final total?"
            ),
        ),
        (
            (
                f"Of {a} desks, {d} are empty. Each occupied desk holds {b} tools, of which {c} "
                "are blunt. How many sharp tools are there if the rest are sharp?"
            ),
            (a - d) * (b - c),
            3,
            (
                f"Count sharp tools at {a} desks. There are {d} vacant desks. Each other desk "
                f"has {b} tools, {c} blunt and the rest sharp."
            ),
        ),
        (
            (
                f"{a} crates each hold {b} empty tubes. Each run uses {d} tubes. After {c} runs, "
                "how many more complete runs are possible?"
            ),
            (a * b) // d - c,
            3,
            (
                f"A run consumes {d} tubes. Starting with {a} crates of {b} tubes, what number "
                f"of full runs remains after {c} runs?"
            ),
        ),
    ]


def rates(a, b, c, d):
    return [
        (
            (
                f"A detector records {a} events per second for {b} seconds. It rejects {d} "
                "events. How many remain?"
            ),
            a * b - d,
            2,
        ),
        (
            (
                f"A field crew marks {a * b} trees in {b} hours at a steady rate. How many trees "
                "per hour?"
            ),
            a,
            1,
        ),
        (
            (
                f"A pump supplies {a} liters per minute while a leak drains {c}. How many liters "
                f"accumulate in {d} minutes?"
            ),
            (a - c) * d,
            2,
        ),
        (
            (
                f"A cart travels at {a} meters per minute for {b} minutes then {d} meters per "
                f"minute for {c} minutes. How far in meters?"
            ),
            a * b + c * d,
            3,
        ),
        (
            (
                f"A sensor records one sample every {b} seconds, starting at second zero. How "
                f"many records through second {a * b}, inclusive?"
            ),
            a + 1,
            2,
            (
                f"Count readings every {b} seconds from time 0 through {a * b} seconds, "
                "including both endpoints."
            ),
        ),
        (
            (
                f"A pump sends {a} mL per second for {b} seconds on each of {d} trials. If {c} "
                "mL is lost per trial, how many mL are collected?"
            ),
            (a * b - c) * d,
            3,
            (
                f"Find the combined mL from {d} trials of {b} seconds at {a} mL per second, "
                f"losing {c} mL each trial."
            ),
        ),
        (
            (
                f"A sensor samples at {a} Hz. How many samples are expected in exactly {d} full "
                "minutes?"
            ),
            a * d * 60,
            2,
            f"At {a} samples each second, how many samples are collected in {d} minutes?",
        ),
        (
            (
                f"A fixed-speed stage moves {a * b} mm in {b} seconds. How far in mm does it "
                f"move in {c} seconds?"
            ),
            a * c,
            2,
            (
                f"Find the motion in mm over {c} seconds if a stage travels {a * b} mm every {b} "
                "seconds."
            ),
        ),
        (
            (
                f"A drill advances {a} mm per minute during a {b}-minute run but is paused for "
                f"{c} of those minutes. How many mm in {d} identical runs?"
            ),
            a * (b - c) * d,
            3,
            (
                f"Each of {d} runs lasts {b} minutes including {c} minutes stopped. At {a} mm "
                "per active minute, find total travel in mm."
            ),
        ),
        (
            (
                f"Two feeders deliver {a} and {b} grains per second. Both run for {d} seconds "
                f"and then {c} grains are removed. How many grains remain?"
            ),
            (a + b) * d - c,
            3,
            (
                f"After {d} seconds of two streams at {a} and {b} grains per second, {c} grains "
                "are discarded. How many remain?"
            ),
        ),
        (
            (
                f"A device logs {a * d} samples in {d} minutes. At this rate how many more "
                f"samples are logged in {b} extra minutes?"
            ),
            a * b,
            2,
            (
                f"If {d} minutes give {a * d} readings, how many readings occur in the next {b} "
                "minutes at constant rate?"
            ),
        ),
        (
            (
                f"A probe descends {b} meters each minute from {a * b} meters above ground. How "
                "many minutes until it reaches ground?"
            ),
            a,
            1,
            (
                f"From a height of {a * b} meters, a steady descent of {b} meters per minute "
                "takes how many minutes to reach zero?"
            ),
        ),
        (
            (
                f"From {a * b * d + c} mL, hold back {c} mL. Split the rest among {b} identical "
                f"pumps. How many minutes to empty one share at {d} mL per minute?"
            ),
            a,
            3,
            (
                f"Reserve {c} mL of {a * b * d + c} mL. Divide the remainder evenly into {b} "
                f"tanks. At {d} mL per minute, when is one tank empty in minutes?"
            ),
        ),
        (
            (
                f"A scale counts {a} drops per minute for {d} minutes. A second scale counts {b} "
                f"per minute for {c} minutes. How many more drops did the first count?"
            ),
            a * d - b * c,
            3,
            (
                f"Find the first total minus the second in drops. The rates are {a} for {d} "
                f"minutes and {b} for {c} minutes, in drops per minute."
            ),
        ),
    ]


def geometry(a, b, c, d):
    return [
        (f"A rectangular tray measures {a} by {b} cm. What is its area in square cm?", a * b, 1),
        (f"A model cube has edge {a} cm. What is its volume in cubic cm?", a**3, 1),
        (
            f"A box has internal dimensions {a}, {b} and {d} cm. Find its capacity in cubic cm.",
            a * b * d,
            2,
        ),
        (
            (
                f"Two square plates of side {b} cm and {d} cm do not overlap. What is their "
                "combined area in square cm?"
            ),
            b * b + d * d,
            3,
        ),
        (
            f"A rectangular plot has sides {a} and {b} m. What is its perimeter in m?",
            2 * (a + b),
            2,
            f"How many meters surround a rectangle measuring {a} m by {b} m?",
        ),
        (
            (
                f"A rectangular plate is {a} by {b} cm. A square hole of side {c} cm is cut out. "
                "What area remains in square cm?"
            ),
            a * b - c * c,
            3,
            (
                f"Find the square cm left after removing a {c} cm square from a {b} by {a} cm "
                "rectangle."
            ),
        ),
        (
            (
                f"A triangle has base {2 * a} cm and perpendicular height {b} cm. What is its "
                "area in square cm?"
            ),
            a * b,
            2,
            f"Compute a triangle's area in square cm for a {b} cm altitude to a {2 * a} cm base.",
        ),
        (
            (
                f"A rectangular sensor has area {a * b} square mm and width {b} mm. What is its "
                "length in mm?"
            ),
            a,
            1,
            f"A rectangle of width {b} mm covers {a * b} square mm. Find the other side in mm.",
        ),
        (
            (
                f"A tank's floor measures {a} by {b} cm. Water depth rises from {c} cm to "
                f"{c + d} cm. What volume in cubic cm was added?"
            ),
            a * b * d,
            3,
            (
                f"How many cubic cm raise water from {c} to {c + d} cm in a tank with a "
                f"rectangular {b} by {a} cm floor?"
            ),
        ),
        (
            (
                f"A rectangular frame has outer dimensions {a + 2 * c} by {b + 2 * c} cm and a "
                f"uniform border of width {c} cm. Find the area of its inner opening in square cm."
            ),
            a * b,
            4,
            (
                f"A border {c} cm wide runs inside all four edges of a {b + 2 * c} by "
                f"{a + 2 * c} cm rectangle. What is the unbordered area in square cm?"
            ),
        ),
        (
            f"A square has perimeter {4 * b} meters. What is its area in square meters?",
            b * b,
            2,
            f"Find the area in square meters inside a square boundary of length {4 * b} meters.",
        ),
        (
            f"A circular disk has radius {b} cm. Use 3 for pi. What is its area in square cm?",
            3 * b * b,
            2,
            (
                "With pi approximated by 3, how many square cm are covered by a circle of "
                f"radius {b} cm?"
            ),
        ),
        (
            (
                f"A beam measures {a} by {b} by {d} cm. What is the area of its four long faces "
                f"in square cm, excluding the {b} by {d} ends?"
            ),
            2 * a * (b + d),
            3,
            (
                f"For a prism of length {a} cm and cross section {b} by {d} cm, find the lateral "
                "area in square cm."
            ),
        ),
        (
            (
                f"A trapezoid has parallel bases {a} and {b} cm and height {2 * d} cm. Find the "
                "area in square cm."
            ),
            (a + b) * d,
            3,
            (
                f"How many square cm are in a trapezoid of height {2 * d} cm whose parallel "
                f"sides measure {b} and {a} cm?"
            ),
        ),
    ]


def records_fn(a, b, c, d):
    return [
        (
            (
                f"A log has {a} entries. An operator adds {b} and deletes {c}. How many entries "
                "does it hold?"
            ),
            a + b - c,
            2,
        ),
        (
            f"The first counter read {a}. Its final reading is {a + b + d}. What is the increase?",
            b + d,
            1,
        ),
        (f"The mean of {b} integer scores is {a}. What is the total of the scores?", a * b, 1),
        (
            (
                f"An archive holds {a} files in each of {b} directories and {c} other files. How "
                f"many files after deleting {d} of them?"
            ),
            a * b + c - d,
            3,
        ),
        (
            f"Three meter readings are {a - b}, {a} and {a + b}. Find the range.",
            2 * b,
            1,
            f"What is the maximum minus minimum of {a + b}, {a - b} and {a}?",
        ),
        (
            (
                f"A survey's {b} data sheets have {a} rows each. There are {c} header rows per "
                f"sheet and {d} other invalid rows in total. How many valid rows remain?"
            ),
            b * (a - c) - d,
            3,
            (
                f"Count valid rows in {b} sheets of {a} rows, excluding {c} headers on each "
                f"sheet and {d} additional invalid rows overall."
            ),
        ),
        (
            f"Measurements in a log are {a}, {b}, {a + d}, {a + b} and {c}. What is the median?",
            a,
            1,
            f"Sort {a + d}, {c}, {a + b}, {b} and {a}. Which value occupies the middle position?",
        ),
        (
            f"A log has {a} rows numbered consecutively from {b}. What is the last row number?",
            a + b - 1,
            2,
            f"Which label ends a run of {a} consecutive row labels beginning at {b}?",
        ),
        (
            (
                f"The average of {b} readings is {a}. An extra reading of {a + d * (b + 1)} "
                "arrives. What is the new average?"
            ),
            a + d,
            4,
            (
                f"Append a value of {a + d * (b + 1)} to {b} values with mean {a}. Find the "
                "resulting mean."
            ),
        ),
        (
            (
                f"Two logbooks list {a} and {b} observations with {c} in common. Of the distinct "
                f"observations {d} are unusable. How many distinct usable observations remain?"
            ),
            a + b - c - d,
            3,
            (
                f"Count unique valid entries in records of size {b} and {a} with an overlap of "
                f"{c}. Exactly {d} unique entries are invalid."
            ),
        ),
        (
            (
                f"In a series numbered 1 to {a * b + c}, every {b}th measurement is invalid. How "
                "many measurements are invalid?"
            ),
            a,
            1,
            (
                f"How many multiples of {b} appear among the integers 1 through {a * b + c}, "
                "inclusive?"
            ),
        ),
        (
            (
                f"Temperatures on three days were {a - b}, {a} and {a + b} degrees. Find the "
                "mean in degrees."
            ),
            a,
            2,
            (
                f"What is the average temperature in degrees for the three observations {a + b}, "
                f"{a} and {a - b}?"
            ),
        ),
        (
            (
                f"The mean of {b} samples is {a}. One value reported as {d} should be "
                f"{d + b * c}. What is the corrected mean?"
            ),
            a + c,
            4,
            (
                f"Correct a mean of {a} over {b} samples by replacing the reading {d} with "
                f"{d + b * c}. What is the new mean?"
            ),
        ),
        (
            (
                f"A table has {a} rows and {b} columns. Its first {d} rows and first {c} columns "
                "are headers. How many cells are outside all headers?"
            ),
            (a - d) * (b - c),
            3,
            (
                f"In an {a} by {b} grid, ignore the top {d} rows and leftmost {c} columns. Count "
                "remaining cells."
            ),
        ),
    ]


@cache
def bank():
    rng = Random(SEED)
    records = []
    used = set()
    for split, (start, end, count) in SPLITS.items():
        for topic, build in enumerate((counts, rates, geometry, records_fn)):
            for f in range(start, end):
                n = 0
                for _ in range(2000):
                    a, b, d = rng.randint(24, 98), rng.randint(6, 16), rng.randint(3, 9)
                    c = rng.randint(2, min(5, b - 1))
                    story, value, steps, *more = build(a, b, c, d)[f]
                    other = more[0] if more else ""
                    if value <= 0 or story in used or (other and other in used):
                        continue
                    used.update([story, other])
                    family = f"{topic}{f:02d}"
                    uid = f"{split}-{family}-{n:02d}"
                    records.append(Item(uid, TOPICS[topic], family, steps, value, story, other))
                    n += 1
                    if n == count:
                        break
                if n != count:
                    raise ValueError(f"Insufficient unique cases in story {f}")
    return tuple(records)


def items(split):
    if split not in SPLITS:
        raise ValueError("Unknown partition")
    return tuple(p for p in bank() if p.uid.startswith(split + "-"))
