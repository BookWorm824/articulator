"""Calibration strip for hinges."""
from __future__ import annotations

from . import knuckle_hinge as kh
from .ball_strip import Strip, label

KEYWORD = "hinge_strip"
CALIBRATES = "hinge"      # which saved number this strip finds:  calibration: hinge

NOTE = """\
HINGE TEST STRIP. One small print that finds the air gap your printer needs between a hinge pin
and its hole. It is a bar with five little flaps along the front, each joined to the bar by its
own print-in-place knuckle hinge. Every hinge has a different gap, from tight to loose, written
on the bar in raised numbers. Print it once, lift each flap, and tell Articulator the number on
the one that frees easily and swings smoothly. That number then replaces the book value
(0.25 mm) for every short hinge. Print a new strip when you change printer, nozzle or plastic.
"""

# Every number the strip is built from.
DEFAULTS = {
    "gaps": (0.15, 0.20, 0.25, 0.30, 0.35),   # air gap of each hinge, mm per side
    "hinge_len": 14.0,      # length of each little hinge, mm
    "thickness": 4.0,       # thickness of the bar and flaps, mm
    "barrel_d": 4.0,        # outside diameter of the knuckles, mm
    "flap": 10.0,           # how far each flap sticks out from its hinge, mm
    "bar": 8.0,             # depth of the bar the numbers are written on, mm
    "spacing": 2.0,         # air between neighbouring flaps, mm
    "text_size": 5.0,       # height of the numbers' font, mm
    "text_rise": 0.6,       # how far the numbers stand up from the bar, mm
    "font": "Arial",
}


def hinge_strip(gaps=DEFAULTS["gaps"], hinge_len=DEFAULTS["hinge_len"], thickness=DEFAULTS["thickness"],
                barrel_d=DEFAULTS["barrel_d"], flap=DEFAULTS["flap"], bar=DEFAULTS["bar"], spacing=DEFAULTS["spacing"],
                text_size=DEFAULTS["text_size"], text_rise=DEFAULTS["text_rise"], font=DEFAULTS["font"]) -> Strip:
    """Build the strip. Each hinge is the real knuckle hinge from knuckle_hinge.py - only the gap changes."""
    from build123d import Align, Box, FontStyle, Pos, Rot, Text, extrude
    gaps = [round(float(g), 3) for g in gaps]
    if not 2 <= len(gaps) <= 10:
        raise ValueError("A test strip needs between 2 and 10 hinges.")
    if spacing < 1:
        raise ValueError("The flaps need at least 1 mm of air between them or they print stuck together.")
    flat = (Align.MIN, Align.MIN, Align.MIN)
    pitch = hinge_len + spacing
    total = pitch * len(gaps) - spacing
    hinges = [kh.knuckle_hinge(length=hinge_len, thickness=thickness, barrel_d=barrel_d, clearance=g,
                               two_stage_over=1e9) for g in gaps]          # one plain gap all along: that is what is being tested
    reach = hinges[0].dims["reach"]
    # built with the pins running along Y (bar on the -X side), then turned so the bar is at the back
    strip_bar = Pos(-reach - bar, 0, 0) * Box(bar, total, thickness, align=flat)
    flaps = []
    for i, h in enumerate(hinges):
        here = Pos(0, i * pitch, 0)
        strip_bar = strip_bar - here * h.relief
    for i, h in enumerate(hinges):
        here = Pos(0, i * pitch, 0)
        strip_bar = strip_bar + here * h.fixed
        flaps.append(here * (Pos(reach, 0, 0) * Box(flap, hinge_len, thickness, align=flat) + h.moving))
    turn = Rot(0, 0, -90)
    strip_bar = turn * strip_bar
    flaps = [turn * f for f in flaps]
    for i, g in enumerate(gaps):
        letters = extrude(Text(label(g), font_size=text_size, font=font, font_style=FontStyle.BOLD), amount=text_rise + 0.1)
        strip_bar = strip_bar + Pos(i * pitch + hinge_len / 2, reach + bar / 2, thickness - 0.1) * letters
    d = hinges[0].dims
    dims = {
        "gaps": gaps, "labels": [label(g) for g in gaps], "hinge_len": hinge_len, "thickness": thickness, "barrel_d": barrel_d,
        "pitch": pitch, "spacing": spacing, "reach": reach, "axis_z": d["axis_z"], "bore_comp": d["bore_comp"],
        "knuckles": d["knuckles"], "length": round(total, 1), "width": round(bar + 2 * reach + flap, 1),
        "height": round(thickness + text_rise, 1),
    }
    return Strip(strip_bar, flaps, dims)


def instructions(dims, book=0.25):
    """Plain steps for using the strip, saved as a text file next to it."""
    first, last = dims["labels"][0], dims["labels"][-1]
    return "\n".join([
        "HINGE TEST STRIP - how to use it",
        "",
        f"What it is: a bar {dims['length']:g} x {dims['width']:g} x {dims['height']:g} mm with {len(dims['gaps'])} little hinged flaps.",
        f"The number behind each flap is its hinge's air gap in mm, from {first} (tightest) to {last} (loosest).",
        "",
        "1. Open hinge_strip.stl in your slicer. Leave it lying flat exactly as it loads. Do not turn it.",
        "2. No supports. No brim. 0.2 mm layers. Your normal settings otherwise.",
        "3. Use the same plastic you will print doors in.",
        "4. Let it cool, take it off the bed, hold the bar down and lift each flap gently to break it free.",
        "5. Pick the SMALLEST number whose flap frees easily and then swings smoothly.",
        "   - Flaps with smaller numbers than that will be stuck, or will snap rather than free.",
        "   - Flaps with bigger numbers will swing but feel rattly.",
        "6. In Articulator press 'Calibrate my printer', choose Hinges, and type that number in.",
        "",
        f"If every flap is stuck, even {last}: your printer is laying down too much plastic.",
        "That is a printer setting (called flow), not a gap problem. Tell Claude and stop here.",
        f"If every flap is loose, even {first}: type {first}.",
        "",
        f"Until you type a number in, Articulator uses the book value of {book:g} mm.",
        "Print a new strip when you change printer, nozzle or brand of plastic.",
        "",
    ])


def self_test():
    """Build the whole strip and check every hinge on it."""
    s = hinge_strip()
    d = s.dims
    assert len(s.tabs) == len(d["gaps"]) == 5, "the strip should have five hinges"
    assert [round(g, 2) for g in d["gaps"]] == [0.15, 0.20, 0.25, 0.30, 0.35]
    assert s.bar.is_valid and len(s.bar.solids()) == 1, "the bar must be one solid piece"
    from build123d import Axis
    for i, (flap, gap) in enumerate(zip(s.tabs, d["gaps"])):
        assert flap.is_valid and len(flap.solids()) == 1, f"flap {i + 1} is not one valid solid"
        shared = s.bar & flap
        assert shared is None or shared.volume < 1e-6, f"flap {i + 1} overlaps the bar"
        air = s.bar.distance_to(flap)
        expected = gap + d["bore_comp"] / 2
        assert abs(air - expected) < 0.02, f"hinge {i + 1}: air gap is {air:.3f} mm, expected {expected:.3f}"
        lifted = flap.rotate(Axis((0, 0, d["axis_z"]), (1, 0, 0)), -90)        # the flap stood straight up
        hit = s.bar & lifted
        assert hit is None or hit.volume < 1e-3, f"flap {i + 1} cannot be lifted"
        if i:
            assert s.tabs[i - 1].distance_to(flap) >= d["spacing"] - 0.01
    low = min(p.bounding_box().min.Z for p in s.solids)
    assert abs(low) < 1e-6, "the strip must lie flat on the bed"
    assert abs(s.bar.bounding_box().max.Z - d["height"]) < 0.01, "the numbers should stand up from the top of the bar"
    return f"{len(s.tabs)} hinges, gaps {d['labels'][0]} to {d['labels'][-1]} mm, strip {d['length']:g} x {d['width']:g} x {d['height']:g} mm"
