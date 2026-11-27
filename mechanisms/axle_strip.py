"""Calibration strip for wheels on axles."""
from __future__ import annotations

from .ball_strip import Strip, label

KEYWORD = "axle_strip"
CALIBRATES = "axle"       # which saved number this strip finds:  calibration: axle

NOTE = """\
WHEEL-AND-AXLE TEST STRIP. One small print that finds the air gap your printer needs between a
wheel and the axle it spins on. It is a comb-shaped frame holding one long axle, with five
little wheels threaded on it, one between each pair of teeth. Every wheel's hole is a different
amount bigger than the axle, from tight to loose, with the gap written behind it in raised
numbers. The wheels print standing up, the way a toy's wheels do, with the axle already through
them. Print it once, spin each wheel with a finger, and tell Articulator the number on the one
that spins freely. That number then replaces the book value (0.4 mm) for every wheel.
"""

# Every number the strip is built from.
DEFAULTS = {
    "gaps": (0.30, 0.35, 0.40, 0.45, 0.50),   # air gap between each wheel's hole and the axle, mm per side
    "axle_d": 4.0,          # axle diameter, mm (the smallest a toy axle should be)
    "wheel_d": 14.0,        # wheel diameter, mm
    "wheel_w": 8.0,         # wheel width, mm
    "side_gap": 0.6,        # air between a wheel's side and the frame, mm (more than the loosest gap, so it never decides)
    "arm": 2.5,             # thickness of each tooth of the frame, mm
    "flat": 0.4,            # how much is shaved off the bottom of each wheel so it stands on the bed while printing, mm
    "rim_gap": 1.2,         # air between the wheels and the bar behind them, mm
    "bar": 7.0,             # depth of the bar the numbers are written on, mm
    "bar_h": 5.0,           # height of that bar, mm
    "text_size": 5.0,       # height of the numbers' font, mm
    "text_rise": 0.6,       # how far the numbers stand up from the bar, mm
    "font": "Arial",
}


def axle_strip(gaps=DEFAULTS["gaps"], axle_d=DEFAULTS["axle_d"], wheel_d=DEFAULTS["wheel_d"], wheel_w=DEFAULTS["wheel_w"],
               side_gap=DEFAULTS["side_gap"], arm=DEFAULTS["arm"], flat=DEFAULTS["flat"], rim_gap=DEFAULTS["rim_gap"],
               bar=DEFAULTS["bar"], bar_h=DEFAULTS["bar_h"], text_size=DEFAULTS["text_size"],
               text_rise=DEFAULTS["text_rise"], font=DEFAULTS["font"]) -> Strip:
    """Build the strip. The axle runs along X; the bar with the numbers is at the back."""
    from build123d import Align, Box, Cylinder, FontStyle, Pos, Rot, Text, extrude
    gaps = [round(float(g), 3) for g in gaps]
    if not 2 <= len(gaps) <= 10:
        raise ValueError("A test strip needs between 2 and 10 wheels.")
    if axle_d < 2 or wheel_d < axle_d + 2 * max(gaps) + 4:
        raise ValueError("The wheels are too small for the axle: leave at least 2 mm of wheel around the hole.")
    if side_gap <= max(gaps):
        raise ValueError("The side gap must be bigger than the loosest wheel gap, or it would decide the result.")
    r, ar = wheel_d / 2, axle_d / 2
    cz = r - flat                                            # height of the axle above the bed
    pitch = wheel_w + 2 * side_gap + arm
    total = pitch * len(gaps) + arm
    low = (Align.MIN, Align.MIN, Align.MIN)

    def along_x(radius, x0, x1):
        return Pos(x0, 0, cz) * (Rot(0, 90, 0) * Cylinder(radius, x1 - x0, align=(Align.CENTER, Align.CENTER, Align.MIN)))

    bar_front = r + rim_gap
    arm_top = cz + ar + 1.5
    frame = Pos(0, bar_front, 0) * Box(total, bar, bar_h, align=low) + along_x(ar, 0, total)
    for k in range(len(gaps) + 1):                           # the teeth of the comb, each holding the axle
        frame = frame + Pos(k * pitch, -ar - 1.5, 0) * Box(arm, bar_front + ar + 1.5 + 0.5, arm_top, align=low)
    wheels = []
    for i, g in enumerate(gaps):
        x0 = i * pitch + arm + side_gap
        wheel = along_x(r, x0, x0 + wheel_w) - along_x(ar + g, x0 - 1, x0 + wheel_w + 1)
        wheel = wheel & (Pos(x0 - 1, -r - 1, 0) * Box(wheel_w + 2, wheel_d + 2, wheel_d + 2, align=low))   # shave the bottom flat
        wheels.append(wheel)
        letters = extrude(Text(label(g), font_size=text_size, font=font, font_style=FontStyle.BOLD), amount=text_rise + 0.1)
        frame = frame + Pos(x0 + wheel_w / 2, bar_front + bar / 2, bar_h - 0.1) * letters
    dims = {
        "gaps": gaps, "labels": [label(g) for g in gaps], "axle_d": axle_d, "wheel_d": wheel_d, "wheel_w": wheel_w,
        "side_gap": side_gap, "pitch": pitch, "axle_z": cz, "bridge": round(wheel_w + 2 * side_gap, 1),
        "length": round(total, 1), "width": round(r + bar_front + bar, 1), "height": round(max(wheel_d - flat, arm_top), 1),
    }
    return Strip(frame, wheels, dims)


def instructions(dims, book=0.4):
    """Plain steps for using the strip, saved as a text file next to it."""
    first, last = dims["labels"][0], dims["labels"][-1]
    return "\n".join([
        "WHEEL-AND-AXLE TEST STRIP - how to use it",
        "",
        f"What it is: a comb-shaped frame {dims['length']:g} x {dims['width']:g} x {dims['height']:g} mm with {len(dims['gaps'])} little wheels on one axle.",
        f"The number behind each wheel is the air gap between its hole and the axle in mm, from {first} (tightest) to {last} (loosest).",
        "",
        "1. Open axle_strip.stl in your slicer. Leave it exactly as it loads, wheels standing up. Do not turn it.",
        "2. No supports. No brim. 0.2 mm layers. Your normal settings otherwise.",
        f"   (The axle crosses {dims['bridge']:g} mm of air inside each wheel. That is short enough to print without help.)",
        "3. Use the same plastic you will print wheels in.",
        "4. Let it cool, take it off the bed, and flick each wheel round with a finger to break it free.",
        "5. Pick the SMALLEST number whose wheel spins freely.",
        "   - Wheels with smaller numbers than that will be stuck or will turn stiffly.",
        "   - Wheels with bigger numbers will spin but wobble.",
        "6. In Articulator press 'Calibrate my printer', choose Wheels, and type that number in.",
        "",
        f"If every wheel is stuck, even {last}: your printer is laying down too much plastic.",
        "That is a printer setting (called flow), not a gap problem. Tell Claude and stop here.",
        f"If every wheel is loose, even {first}: type {first}.",
        "",
        f"Until you type a number in, Articulator uses the book value of {book:g} mm.",
        "Print a new strip when you change printer, nozzle or brand of plastic.",
        "",
    ])


def self_test():
    """Build the whole strip and check every wheel on it."""
    from build123d import Axis
    s = axle_strip()
    d = s.dims
    assert len(s.tabs) == len(d["gaps"]) == 5, "the strip should have five wheels"
    assert [round(g, 2) for g in d["gaps"]] == [0.30, 0.35, 0.40, 0.45, 0.50]
    assert s.bar.is_valid and len(s.bar.solids()) == 1, "the frame, teeth and axle must be one solid piece"
    for i, (wheel, gap) in enumerate(zip(s.tabs, d["gaps"])):
        assert wheel.is_valid and len(wheel.solids()) == 1, f"wheel {i + 1} is not one valid solid"
        shared = s.bar & wheel
        assert shared is None or shared.volume < 1e-6, f"wheel {i + 1} overlaps the frame"
        air = s.bar.distance_to(wheel)
        assert abs(air - gap) < 0.02, f"wheel {i + 1}: air gap is {air:.3f} mm, the label says {gap}"
        spun = wheel.rotate(Axis((0, 0, d["axle_z"]), (1, 0, 0)), 137)          # turned part of the way round
        hit = s.bar & spun
        assert hit is None or hit.volume < 1e-3, f"wheel {i + 1} cannot turn"
        assert abs(wheel.bounding_box().min.Z) < 1e-6, f"wheel {i + 1} must stand on the bed"
    assert abs(s.bar.bounding_box().min.Z) < 1e-6, "the frame must sit on the bed"
    assert d["bridge"] <= 15, "the axle should not have to cross more than 15 mm of air"
    return f"{len(s.tabs)} wheels, gaps {d['labels'][0]} to {d['labels'][-1]} mm, strip {d['length']:g} x {d['width']:g} x {d['height']:g} mm"
