"""Calibration strip for ball joints."""
from __future__ import annotations

from dataclasses import dataclass

from . import ball_joint as bj

KEYWORD = "ball_strip"
CALIBRATES = "ball"       # which saved number this strip finds:  calibration: ball

NOTE = """\
BALL-JOINT TEST STRIP. One small print that finds the real air gap your printer needs. It is a
bar with seven identical little ball joints in a row. Each joint has a different gap between
ball and socket, from tight to loose, and its gap is written on top in raised numbers. Print it
once in the plastic you use for toys, wiggle each tab, and tell Articulator the number on the
one that moves best. That number then replaces the book value (0.25 mm) for every ball joint.
Print a new strip whenever you change printer, nozzle or brand of plastic.
"""

# Every number the strip is built from.
DEFAULTS = {
    "gaps": (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45),   # air gap of each joint, mm per side
    "ball_d": 8.0,          # ball diameter of every joint, mm
    "wall": 2.0,            # plastic around the biggest socket, mm
    "tab_length": 12.0,     # how far each wiggle tab sticks out from the bar, mm
    "tab_spacing": 2.0,     # air between neighbouring tabs, mm
    "text_size": 5.5,       # height of the numbers' font, mm
    "text_rise": 0.6,       # how far the numbers stand up from the bar, mm
    "font": "Arial",
}


@dataclass
class Strip:
    """The strip as CAD solids, lying on the bed (Z = 0) ready to print.
    The bar runs along X with the tightest joint on the left; the tabs point to the front (-Y)."""
    bar: object              # the socket bar with the numbers on top - one solid
    tabs: list               # one ball-and-tab solid per joint, in the same order as the gaps
    dims: dict               # sizes, for the instructions and checks

    @property
    def solids(self):
        return [self.bar, *self.tabs]


def label(gap):
    """The number written on the strip for a gap, e.g. 0.25."""
    return f"{gap:.2f}"


def ball_strip(gaps=DEFAULTS["gaps"], ball_d=DEFAULTS["ball_d"], wall=DEFAULTS["wall"],
               tab_length=DEFAULTS["tab_length"], tab_spacing=DEFAULTS["tab_spacing"],
               text_size=DEFAULTS["text_size"], text_rise=DEFAULTS["text_rise"], font=DEFAULTS["font"]) -> Strip:
    """Build the strip. Each joint is the real ball joint from ball_joint.py - only the gap changes."""
    from build123d import Align, Box, FontStyle, Pos, Rot, Text, extrude
    gaps = [round(float(g), 3) for g in gaps]
    if not 2 <= len(gaps) <= 12:
        raise ValueError("A test strip needs between 2 and 12 joints.")
    if tab_spacing < 1:
        raise ValueError("The tabs need at least 1 mm of air between them or they print stuck together.")
    joint = {k: v for k, v in bj.DEFAULTS.items() if k not in ("ball_d", "clearance", "cut_radius")}
    probes = [bj.sizes(ball_d=ball_d, clearance=g, cut_radius=1.0, **joint) for g in gaps]

    # every joint gets the same block, sized for the loosest (biggest) socket
    side = round(max(p["socket_d"] for p in probes) + 2 * wall, 1)        # block height, and tab width
    back = round(max(-p["centre_z"] + p["socket_d"] / 2 for p in probes) + wall, 1)   # bar depth behind the cut
    front = joint["gap"] / 2 + tab_length
    pitch = side + tab_spacing                                           # distance from one joint to the next

    lay = Pos(0, 0, side / 2) * Rot(90, 0, 0)        # lie it down: tabs point to the front, underside on the bed
    bar, tabs = None, []
    for i, g in enumerate(gaps):
        j = bj.ball_joint(ball_d=ball_d, clearance=g, cut_radius=pitch, **joint)
        cell = Pos(0, 0, -back) * Box(pitch, side, back + front, align=(Align.CENTER, Align.CENTER, Align.MIN))
        halves = sorted((cell - j.gap_cutter).solids(), key=lambda s: s.center().Z)
        if len(halves) != 2:
            raise ValueError("A joint on the strip did not separate into two pieces.")
        socket_block = halves[0] - j.socket_cutter
        slim = Pos(0, 0, -back) * Box(side, side, back + front, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tab = (halves[1] & slim) + j.stud
        here = Pos(i * pitch, 0, 0) * lay
        bar = here * socket_block if bar is None else bar + here * socket_block
        tabs.append(here * tab)

    # the numbers, standing up from the top of the bar, readable from the front
    text_y = (joint["gap"] / 2 + probes[0]["rim_rise"] + back) / 2 + 0.6
    for i, g in enumerate(gaps):
        letters = extrude(Text(label(g), font_size=text_size, font=font, font_style=FontStyle.BOLD), amount=text_rise + 0.1)
        bar = bar + Pos(i * pitch, text_y, side - 0.1) * letters

    dims = {
        "gaps": gaps, "labels": [label(g) for g in gaps], "ball_d": ball_d, "wall": wall,
        "side": side, "pitch": pitch, "tab_spacing": tab_spacing,
        "length": round(pitch * len(gaps), 1), "width": round(back + front, 1), "height": round(side + text_rise, 1),
        "mouth_d": probes[0]["mouth_d"], "socket_d": [p["socket_d"] for p in probes],
    }
    return Strip(bar, tabs, dims)


def instructions(dims, book=0.25):
    """Plain steps for using the strip, saved as a text file next to it."""
    first, last = dims["labels"][0], dims["labels"][-1]
    return "\n".join([
        "BALL-JOINT TEST STRIP - how to use it",
        "",
        f"What it is: a bar {dims['length']:g} x {dims['width']:g} x {dims['height']:g} mm with {len(dims['gaps'])} little ball joints.",
        f"The number on top of each joint is its air gap in mm, from {first} (tightest) to {last} (loosest).",
        "",
        "1. Open ball_strip.stl in your slicer. Leave it lying flat exactly as it loads. Do not turn it.",
        "2. No supports. No brim. 0.2 mm layers. Your normal settings otherwise.",
        "3. Use the same plastic you will print toys in.",
        "4. Let it cool, take it off the bed, and give each tab a gentle twist to break it free.",
        "5. Pick the SMALLEST number whose tab breaks free easily and then moves smoothly.",
        "   - Tabs with smaller numbers than that will be stuck or gritty.",
        "   - Tabs with bigger numbers will move but feel floppy.",
        "6. In Articulator press 'Calibrate my printer' and type that number in.",
        "",
        f"If every tab is stuck, even {last}: your printer is laying down too much plastic.",
        "That is a printer setting (called flow), not a gap problem. Tell Claude and stop here.",
        f"If every tab is loose, even {first}: type {first}. Your printer is very precise.",
        "",
        f"Until you type a number in, Articulator uses the book value of {book:g} mm.",
        "Print a new strip when you change printer, nozzle or brand of plastic.",
        "",
    ])


def self_test():
    """Build the whole strip and check every joint on it."""
    s = ball_strip()
    d = s.dims
    assert len(s.tabs) == len(d["gaps"]) == 7, "the strip should have seven joints"
    assert [round(g, 2) for g in d["gaps"]] == [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    assert s.bar.is_valid and len(s.bar.solids()) == 1, "the bar must be one solid piece"
    for i, (tab, gap) in enumerate(zip(s.tabs, d["gaps"])):
        assert tab.is_valid and len(tab.solids()) == 1, f"tab {i + 1} is not one valid solid"
        shared = s.bar & tab
        assert shared is None or shared.volume < 1e-6, f"tab {i + 1} overlaps the bar"
        air = s.bar.distance_to(tab)
        assert abs(air - gap) < 0.02, f"joint {i + 1}: air gap is {air:.3f} mm, the label says {gap}"
        assert d["mouth_d"] < d["ball_d"], "the ball must not be able to fall out"
        if i:
            between = s.tabs[i - 1].distance_to(tab)
            assert between >= d["tab_spacing"] - 0.01, f"tabs {i} and {i + 1} are only {between:.2f} mm apart"
    low = min(p.bounding_box().min.Z for p in s.solids)
    assert abs(low) < 1e-6, "the strip must sit flat on the bed"
    top = s.bar.bounding_box().max.Z
    assert abs(top - d["height"]) < 0.01, "the numbers should stand up from the top of the bar"
    return f"{len(s.tabs)} joints, gaps {d['labels'][0]} to {d['labels'][-1]} mm, strip {d['length']:g} x {d['width']:g} x {d['height']:g} mm"
