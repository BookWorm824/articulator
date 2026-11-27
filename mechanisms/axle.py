"""Axles: wheels printed in place, and snap-on wheels on a separate axle."""
from __future__ import annotations

import math

from . import wheel as wh

KEYWORD = "axle"          # the word used in a recipe

NOTE = """\
AXLES. Two ways to put wheels on a flat chassis. PRINTED IN PLACE: each wheel stands in its own
well cut through the deck, on a short fixed axle held by a block of chassis on either side.
Everything prints as one piece, deck downwards, and rolls as soon as it is turned over. Because
the axle is held on both sides of the wheel it only has to cross the width of the wheel in thin
air, which a printer manages without supports. SNAP-ON: a thicker separate axle with one flat
side is pushed through two blocks under the deck, and a wheel is pushed onto each end until the
axle's split tip springs open inside the wheel's hubcap recess. The wheels turn with the axle.
This is the stronger kind, and the one to use for anything a small child will play with.
"""

# Every number the two kinds of axle are built from.
DEFAULTS = {
    "axle_d": 4.0,          # axle diameter, mm (never less than 4 on a toy)
    "clearance": 0.4,       # air gap round a turning axle, mm per side
    "side_gap": 0.6,        # air between a wheel's side and the chassis, mm
    "rim_gap": 1.2,         # air between a wheel's tyre and the ends of its well, mm
    "boss": 2.5,            # thickness of the block of chassis holding the axle each side of a wheel, mm
    "boss_wall": 1.5,       # plastic left round the axle in that block, mm
    "flat": 0.4,            # printed in place: how much of each wheel's bottom is shaved so it stands on the bed, mm
    "snap_axle_d": 5.0,     # snap-on: the separate axle's diameter, mm
    "axle_flat": 0.5,       # snap-on: depth of the flat along the axle (it lies on this to print, and it keys the wheels), mm
    "fit": 0.15,            # snap-on: air gap between the axle and a wheel pushed onto it, mm per side
    "barb": 0.35,           # snap-on: how far each side of the split tip stands out, mm
    "barb_len": 1.6,        # snap-on: length of the tip's sloped nose, mm
    "slot_w": 1.3,          # snap-on: width of the split in the tip, mm
    "snap_boss": 4.0,       # snap-on: thickness of each block the axle passes through, mm
}
MIN_AXLE_D = 4.0            # an axle thinner than this is a breakage risk
MAX_BRIDGE = 15.0           # an axle crossing more air than this is likely to sag
SAFE_STRETCH = 2.5          # percent - PLA prongs asked to bend further than about this tend to crack


def _along_y(radius, y0, y1, x=0.0, z=0.0):
    from build123d import Align, Cylinder, Pos, Rot
    return Pos(x, y0, z) * (Rot(-90, 0, 0) * Cylinder(radius, y1 - y0, align=(Align.CENTER, Align.CENTER, Align.MIN)))


def stood_up(wheel_solid, width, outward, height, shave=True):
    """A wheel from wheel.py (lying flat) stood on its tyre with its axle along Y, centred on y = 0,
    its hubcap side facing +Y (outward = 1) or -Y (outward = -1), its axle `height` above the bed."""
    from build123d import Align, Box, Pos, Rot
    if outward > 0:
        w = Pos(0, -width / 2, 0) * (Rot(-90, 0, 0) * wheel_solid)
    else:
        w = Pos(0, width / 2, 0) * (Rot(90, 0, 0) * wheel_solid)
    w = Pos(0, 0, height) * w
    if shave:                                                # nothing can print below the bed
        w = w & Box(400, 400, 400, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return w


def pip_sizes(wheel_d, wheel_w, thickness, axle_d=DEFAULTS["axle_d"], clearance=DEFAULTS["clearance"],
              side_gap=DEFAULTS["side_gap"], rim_gap=DEFAULTS["rim_gap"], boss=DEFAULTS["boss"],
              boss_wall=DEFAULTS["boss_wall"], flat=DEFAULTS["flat"]):
    if clearance <= 0:
        raise ValueError("The air gap must be more than 0, or the wheel fuses to its axle.")
    if side_gap <= clearance:
        side_gap = clearance + 0.2                           # the sides must never be tighter than the hole
    r, ar = wheel_d / 2, axle_d / 2
    height = r - flat                                        # axle height above the bed while printing
    clear = r - ar - boss_wall                               # ground clearance once it is turned over
    if clear < 1.0:
        raise ValueError(f"{wheel_d:g} mm wheels are too small for a {axle_d:g} mm axle: the chassis would drag on the ground. Use bigger wheels.")
    return {"axle_d": axle_d, "clearance": clearance, "bore_d": axle_d + 2 * clearance, "side_gap": side_gap, "rim_gap": rim_gap,
            "boss": boss, "boss_len": axle_d + 2 * boss_wall + 2.0, "boss_top": height + ar + boss_wall, "axle_z": height,
            "flat": flat, "bridge": wheel_w + 2 * side_gap, "ground_clearance": clear,
            "well": [wheel_d + 2 * rim_gap, wheel_w + 2 * side_gap], "reach": wheel_w / 2 + side_gap + boss}


def pip_unit(wheel_d, wheel_w, thickness, outward=1, tread="smooth", hubcap=True, **more):
    """One printed-in-place wheel and its housing, centred on the origin with the axle along Y, deck downwards.
    Returns (well to cut from the deck, housing to add to the deck, the wheel, dims)."""
    from build123d import Align, Box, Pos
    d = pip_sizes(wheel_d, wheel_w, thickness, **more)
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    well = Pos(0, 0, -1) * Box(d["well"][0], d["well"][1], thickness + 2, align=low)
    housing = _along_y(d["axle_d"] / 2, -d["reach"], d["reach"], z=d["axle_z"])
    for side in (-1, 1):
        y = side * (wheel_w / 2 + d["side_gap"] + d["boss"] / 2)
        housing = housing + Pos(0, y, 0) * Box(d["boss_len"], d["boss"], d["boss_top"], align=low)
    solid, ws = wh.wheel(d=wheel_d, width=wheel_w, tread=tread, hubcap=hubcap, bore_d=d["bore_d"], bore="round")
    wheel = stood_up(solid, wheel_w, outward, d["axle_z"])
    return well, housing, wheel, {**d, "wheel": ws}


def snap_sizes(wheel_d, wheel_w, thickness, deck_w, axle_d=DEFAULTS["snap_axle_d"], clearance=DEFAULTS["clearance"],
               side_gap=DEFAULTS["side_gap"], boss_wall=DEFAULTS["boss_wall"], axle_flat=DEFAULTS["axle_flat"],
               fit=DEFAULTS["fit"], barb=DEFAULTS["barb"], barb_len=DEFAULTS["barb_len"], slot_w=DEFAULTS["slot_w"],
               snap_boss=DEFAULTS["snap_boss"], hub_ring=0.5):
    ar = axle_d / 2
    bore_r = ar + clearance                                  # the hole in the chassis block the axle turns in
    axle_z = thickness + 1.2 + bore_r                        # height of the axle above the bed, deck downwards
    hub_depth = barb_len + 0.6                               # the recess is deep enough to hide the axle's tip
    hub_d = max(round(0.6 * wheel_d, 1), axle_d + 2 * barb + 2.0)
    bore_len = wheel_w + hub_ring - hub_depth                # length of the hole through the wheel
    if bore_len < 3:
        raise ValueError("The wheel is too narrow for a snap-on axle. Make it at least 6 mm wide.")
    half = deck_w / 2 + side_gap + bore_len + 0.2 + barb_len # from the middle of the chassis to the axle's very tip
    prong = bore_len + barb_len + 1.0                        # length of the split
    stretch = 150.0 * ((axle_d - slot_w) / 2) * barb / prong ** 2
    clear = wheel_d / 2 - bore_r - boss_wall
    if clear < 1.0:
        raise ValueError(f"{wheel_d:g} mm wheels are too small for a {axle_d:g} mm snap-on axle: the chassis would drag on the ground. Use bigger wheels.")
    return {"axle_d": axle_d, "clearance": clearance, "bore_d": 2 * bore_r, "axle_z": axle_z, "side_gap": side_gap,
            "axle_flat": axle_flat, "fit": fit, "barb": barb, "barb_len": barb_len, "slot_w": slot_w, "prong": prong,
            "length": 2 * half, "hub_depth": hub_depth, "hub_d": hub_d, "hub_ring": hub_ring, "bore_len": bore_len,
            "wheel_bore_d": axle_d + 2 * fit, "snap_boss": snap_boss, "boss_len": 2 * bore_r + 2 * boss_wall + 1.0,
            "boss_top": axle_z + bore_r + boss_wall, "wheel_y": deck_w / 2 + side_gap + hub_ring + wheel_w / 2,
            "ground_clearance": clear, "stretch": stretch, "top_of_wheel": axle_z - wheel_d / 2}


def snap_axle(d):
    """The separate axle, lying on its flat ready to print, along X and centred. Each end is split in two,
    with a sloped nose that springs open inside the wheel's hubcap recess."""
    from build123d import Align, Box, Cylinder, Plane, Polygon, Pos, Rot, extrude
    r, length = d["axle_d"] / 2, d["length"]
    cz = r - d["axle_flat"]                                  # height of the axle's centre line when it lies on its flat
    rod = Pos(-length / 2, 0, cz) * (Rot(0, 90, 0) * Cylinder(r, length, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    nose = None
    for end in (-1, 1):
        tip = end * length / 2
        rod = rod - Pos(tip - end * d["prong"] / 2, 0, -1) * Box(d["prong"], d["slot_w"], 2 * r + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for side in (-1, 1):                                 # a wedge on each prong: thin at the tip, a square shoulder behind
            back = tip - end * d["barb_len"]
            wedge = Polygon((tip, side * (r - 0.6)), (back, side * (r + d["barb"])), (back, side * (r - 0.6)), align=None)
            block = extrude(Plane.XY * wedge, amount=2 * r)
            nose = block if nose is None else nose + block
            # ...and the prong's own corner is sloped off to match, so the nose is a clean ramp
            cut = Polygon((tip + end * 0.01, side * (r - 0.6)), (tip + end * 0.01, side * (r + 1)), (back, side * (r + 1)),
                          (back, side * (r + d["barb"])), align=None)
            rod = rod - Pos(0, 0, -1) * extrude(Plane.XY * cut, amount=2 * r + 2)
    fat = Pos(-length / 2, 0, cz) * (Rot(0, 90, 0) * Cylinder(r + d["barb"], length, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    rod = rod + (nose & fat)
    return rod & Box(length + 2, 4 * r, 4 * r, align=(Align.CENTER, Align.CENTER, Align.MIN))      # the flat it prints on


def snap_boss(d, thickness):
    """One block the snap-on axle passes through, standing on the deck (deck downwards), centred on the origin, axle along Y."""
    from build123d import Align, Box
    block = Box(d["boss_len"], d["snap_boss"], d["boss_top"], align=(Align.CENTER, Align.CENTER, Align.MIN))
    return block - _along_y(d["bore_d"] / 2, -d["snap_boss"], d["snap_boss"], z=d["axle_z"])


def snap_wheel(d, wheel_d, wheel_w, tread="smooth"):
    """A snap-on wheel, lying flat ready to print: a D-shaped hole, a deep hubcap recess for the axle's tip to open in,
    and a raised ring on the inner face."""
    return wh.wheel(d=wheel_d, width=wheel_w, tread=tread, hubcap=True, hub_d=d["hub_d"], hub_depth=d["hub_depth"],
                    bore_d=d["wheel_bore_d"], bore="d", bore_flat=d["axle_flat"], hub_ring=d["hub_ring"])


def assembled_axle(axle, d):
    """The separate axle moved from the way it prints to where it sits in the chassis: along Y, at its working height."""
    from build123d import Pos, Rot
    r = d["axle_d"] / 2
    return Pos(0, 0, d["axle_z"]) * (Rot(0, 0, 90) * (Pos(0, 0, -(r - d["axle_flat"])) * axle))


def assembled_wheel(wheel_solid, d, wheel_w, side):
    """A snap-on wheel moved from the way it prints to where it sits on the axle, on the +Y (side = 1) or -Y side."""
    from build123d import Pos, Rot
    # turn the hole's flat so that, once the wheel is stood up, it faces down like the axle's flat
    w = Rot(0, 0, 180) * wheel_solid if side > 0 else wheel_solid
    w = stood_up(w, wheel_w, side, d["axle_z"], shave=False)
    return Pos(0, side * d["wheel_y"], 0) * w


def self_test():
    """Build one of each and check they are real, working axles."""
    from build123d import Axis, Pos
    # printed in place: free, captive, able to turn
    well, housing, wheel, d = pip_unit(16.0, 8.0, 4.0)
    assert housing.is_valid and len(housing.solids()) == 1, "the axle and its two blocks must be one solid"
    assert wheel.is_valid and len(wheel.solids()) == 1
    shared = housing & wheel
    assert shared is None or shared.volume < 1e-6, "the wheel overlaps its axle"
    air = housing.distance_to(wheel)
    assert abs(air - d["clearance"]) < 0.02, f"air gap is {air:.3f} mm, expected {d['clearance']}"
    assert abs(d["bore_d"] - (d["axle_d"] + 2 * d["clearance"])) < 1e-9
    for angle in (40, 137, 250):
        hit = housing & wheel.rotate(Axis((0, 0, d["axle_z"]), (0, 1, 0)), angle)
        assert hit is None or hit.volume < 1e-3, f"the wheel cannot turn ({angle} degrees)"
    assert abs(wheel.bounding_box().min.Z) < 1e-6 and d["bridge"] <= MAX_BRIDGE and d["axle_d"] >= MIN_AXLE_D
    for push in ((0, 1.5, 0), (2.0, 0, 0), (0, 0, 2.0)):
        hit = housing & (Pos(*push) * wheel)
        assert hit is not None and hit.volume > 0.01, "the wheel can come off its axle"
    # snap-on: the axle turns in its block, the wheels are keyed and held by the split tip
    s = snap_sizes(16.0, 8.0, 4.0, deck_w=40.0)
    axle = snap_axle(s)
    assert axle.is_valid and len(axle.solids()) == 1 and abs(axle.bounding_box().min.Z) < 1e-6, "the axle must be one solid lying on its flat"
    assert abs(axle.bounding_box().max.X - axle.bounding_box().min.X - s["length"]) < 0.01
    boss = snap_boss(s, 4.0)
    in_place = assembled_axle(axle, s)
    assert abs(boss.distance_to(in_place) - s["clearance"]) < 0.03, "the axle should turn in its block with the usual air gap"
    wheel_flat, ws = snap_wheel(s, 16.0, 8.0)
    assert wheel_flat.is_valid and len(wheel_flat.solids()) == 1
    for side in (-1, 1):
        on = assembled_wheel(wheel_flat, s, 8.0, side)
        hit = in_place & on
        assert hit is None or hit.volume < 1e-4, "the wheel does not fit on the axle"
        off = Pos(0, side * 1.2, 0) * on                    # pulled outwards: the tip's shoulders are in the way
        hit = in_place & off
        assert hit is not None and hit.volume > 0.005, "nothing holds the wheel on the axle"
        turned = on.rotate(Axis((0, 0, s["axle_z"]), (0, 1, 0)), 90)      # twisted on the axle: the flat stops it
        hit = in_place & turned
        assert hit is not None and hit.volume > 0.01, "the wheel can spin on the axle instead of turning with it"
    assert s["axle_d"] >= MIN_AXLE_D and s["stretch"] < SAFE_STRETCH, f"the axle's tip would bend {s['stretch']:.1f}%"
    return (f"printed in place: {d['axle_d']:g} mm axle, {air:.2f} mm air gap, crosses {d['bridge']:g} mm of air; "
            f"snap-on: {s['axle_d']:g} mm axle {s['length']:.1f} mm long, tip bends {s['stretch']:.1f}%")
