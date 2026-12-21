"""Worked pilot only. Recompute the integer keys independently before a confirmatory run."""

import json
from fractions import Fraction as F
from pathlib import Path


def items():
    items = []

    def add(name, level, question, value):
        assert value == int(value)
        items.append({"id": name, "level": level, "question": question, "answer": int(value)})

    add(
        "motion",
        "basic",
        "A tram starts from rest, accelerates at 3 m/s² for 8 s and then coasts at the "
        "final speed for 11 s. How far does it travel in meters?",
        3 * 8**2 // 2 + 3 * 8 * 11,
    )
    add(
        "optics",
        "basic",
        "An object sits 30 cm in front of a thin converging lens of focal length 12 cm. "
        "Find the distance from the lens to its real image in cm.",
        1 / (F(1, 12) - F(1, 30)),
    )
    add(
        "orbit",
        "basic",
        "Two negligible-mass satellites follow circular orbits around the same planet. "
        "The inner one has a 6-hour period. The outer orbital radius is nine times the "
        "inner radius. What is the outer period in hours?",
        6 * 27,
    )
    add(
        "gas",
        "basic",
        "A sealed ideal gas starts at 120 kPa and 300 K. Its absolute temperature is "
        "raised to 450 K while its volume falls to three quarters of its initial value. "
        "What is the final pressure in kPa?",
        120 * F(450, 300) * F(4, 3),
    )
    add(
        "wave",
        "basic",
        "A string fixed at both ends is 1.5 m long. Its third harmonic has frequency 240 "
        "Hz. What is the wave speed in meters per second?",
        240 * 2 * F(3, 2) / 3,
    )
    add(
        "sampling",
        "basic",
        "One sensor records every 12 s and another every 18 s, both starting at time "
        "zero. Over the first six minutes, including both endpoints, how many times do "
        "they record together?",
        360 // 36 + 1,
    )
    add(
        "flow",
        "basic",
        "An ideal pump fills a tank at 36 L/min. A drain removes 9 L/min for the first 4 "
        "minutes then closes. Starting empty, how many liters are in the tank after 11 "
        "minutes?",
        36 * 11 - 9 * 4,
    )
    add(
        "radiation",
        "basic",
        "A small spherical blackbody radiates 96 W. Its radius is halved and absolute "
        "temperature doubled. What is its new emitted power in W?",
        96 * F(1, 4) * 2**4,
    )
    add(
        "springs",
        "basic",
        "Two ideal springs of stiffness 120 and 240 N/m are connected in series, with the "
        "pair placed in parallel with a 40 N/m spring. Find the total stiffness in N/m.",
        1 / (F(1, 120) + F(1, 240)) + 40,
    )
    add(
        "buoyancy",
        "basic",
        "A solid floats at rest in water of density 1000 kg/m³. One fifth of its volume "
        "is above the surface. Ignore air buoyancy. What is its mean density in kg/m³?",
        1000 * F(4, 5),
    )
    add(
        "light",
        "basic",
        "An ideal point lamp is 2 m from a small perpendicular detector. The lamp moves "
        "to 5 m away and its power doubles. What percentage of the original irradiance is "
        "now received?",
        200 * F(2, 5) ** 2,
    )
    add(
        "clock",
        "basic",
        "A device's clock runs 250 parts per million fast. Over exactly eight hours of "
        "reference time, how many milliseconds does the device gain?",
        8 * 3600 * 1000 * F(250, 10**6),
    )
    add(
        "collision",
        "advanced",
        "In the ground frame a 3 kg cart traveling east at 8 m/s sticks to a 1 kg cart "
        "traveling west at 4 m/s. Observe this collision from a frame moving east at 2 "
        "m/s relative to the ground. How many joules of kinetic energy are lost in that "
        "moving frame in the collision?",
        F(1, 2) * F(3, 4) * 12**2,
    )
    add(
        "latent",
        "advanced",
        "In an insulated vessel, 0.10 kg of ice at 0 °C is mixed into 0.50 kg of liquid "
        "water at 40 °C. Use latent heat 336 kJ/kg and water heat capacity 4.2 "
        "kJ/(kg·°C). Neglect the vessel. What is the final equilibrium temperature in °C?",
        (F(1, 2) * F(42, 10) * 40 - F(1, 10) * 336) / (F(6, 10) * F(42, 10)),
    )
    add(
        "isotope",
        "advanced",
        "A detector reads 1664 counts per minute at time zero and 464 after 6 hours. A "
        "single source has a known half-life of 3 hours, and the background is constant. "
        "Treat counts as expected values. What is the reading after 12 hours?",
        64 + 1600 // 16,
    )
    add(
        "geodesy",
        "advanced",
        "A sensor reports local gravitational acceleration of 9720 mm/s² on a spherical "
        "planet. At an altitude of half the planet's radius above the surface, ignoring "
        "rotation and other bodies, what will it report in mm/s²?",
        9720 * F(2, 3) ** 2,
    )
    add(
        "converter",
        "advanced",
        "An instrument uses an ideal 12-bit unipolar converter spanning [0, 8) V, with "
        "code floor(4096 times voltage divided by 8). A sensor gives 0.25 V at zero "
        "pressure plus 12.5 mV per kPa. The signal is amplified by exactly 2 before "
        "conversion. What code represents 60 kPa?",
        4096 * (F(1, 4) + 60 * F(125, 10000)) * 2 / 8,
    )
    add(
        "diffusion",
        "advanced",
        "An ensemble performs isotropic diffusion on a plane with mean squared "
        "displacement 4Dt. After 3 seconds its root mean square displacement is 12 mm. "
        "Then the diffusion coefficient halves for the next 18 seconds. Increments are "
        "independent. What is the final root mean square displacement from the starting "
        "point, in mm?",
        (12**2 + 4 * 6 * 18) ** 0.5,
    )
    add(
        "filters",
        "advanced",
        "A source emits 1600 equally energetic photons per second with unpolarized light. "
        "Ideal linear polarizers have axes at 0°, 45°, 90°, and 135° in order. Ignoring "
        "losses other than polarization, what is the expected output in photons per "
        "second?",
        1600 * F(1, 2) ** 4,
    )
    add(
        "averaging",
        "advanced",
        "Five equally noisy independent instruments have one-reading variance 180 in "
        "squared units. Their mean is reported with an additive shared calibration offset "
        "independent of those readings, with variance 13. What is the standard deviation "
        "of the report in the original units?",
        (180 / 5 + 13) ** 0.5,
    )
    add(
        "array",
        "advanced",
        "A camera has 512 by 768 active pixels at 12 bits per pixel, packed without "
        "padding. Each frame adds a 512-byte header. How many KiB are needed for 12 "
        "frames? One KiB is 1024 bytes.",
        (512 * 768 * 12 // 8 + 512) * 12 // 1024,
    )
    add(
        "expansion",
        "advanced",
        "A long metal wire has length 25 m at 20 °C. Its first 10 m warms to 70 °C while "
        "the other 15 m cools to 0 °C. Use a linear expansion coefficient of 12 parts per "
        "million per °C with no constraints. What is the net increase in micrometers?",
        (10 * 50 - 15 * 20) * 12,
    )
    add(
        "reflection",
        "advanced",
        "A sound pulse travels vertically down through 300 m of water at 1500 m/s and "
        "then through sediment at 2000 m/s. It reflects at the bottom of the sediment and "
        "returns along its original path after 0.86 s total. How thick is the sediment in "
        "meters?",
        (F(86, 200) - F(300, 1500)) * 2000,
    )
    add(
        "strobe",
        "advanced",
        "An unmarked rotating disk has one unique dot. A camera captures 24 frames per "
        "second. The disk actually rotates clockwise at 1050 revolutions per minute. "
        "Under the minimum-angle interpretation between adjacent frames, how many "
        "revolutions per minute counterclockwise does it appear to rotate?",
        24 * 60 - 1050,
    )
    return items


def main():
    data = items()
    assert len(set(r["id"] for r in data)) == len(data) == 24
    Path(__file__).with_name("probes.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data)
    )


if __name__ == "__main__":
    main()
