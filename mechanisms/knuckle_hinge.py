"""Print-in-place knuckle hinge."""
from __future__ import annotations

import math
from dataclasses import dataclass

KEYWORD = "knuckle"       # the word used in a recipe:  hinge: {style: knuckle}

NOTE = """\
PRINT-IN-PLACE KNUCKLE HINGE. A row of short barrels (knuckles) along the edge between two flat
panels, alternately joined to one panel and the other, with a pin running through all of them.
The pin is printed as part of the fixed panel's knuckles, and the moving panel's knuckles have
a slightly bigger hole around it, so the door comes off the bed already hinged and opens without
any assembly. There is always an odd number of knuckles, so the pin is held at both ends and can
never slide out. The fixed panel's edge is sloped so the door stops against it at 110 degrees
instead of bending its own hinge. Use it for small doors, gates, lids and flaps up to about
80 mm tall. Taller doors that will be yanked by a child want the stronger separate-pin hinge.
"""

# Every number the hinge is built from. Nothing else is hidden in the code below.
DEFAULTS = {
    "length": 40.0,         # length of the hinge along its pin = height of the door, mm
    "thickness": 4.0,       # thickness of the two panels it joins, mm
    "barrel_d": 4.0,        # outside diameter of the knuckles, mm
    "knuckles": 0,          # how many knuckles: an odd number. 0 = choose (3, or 5 for doors over 60 mm)
    "clearance": 0.25,      # air gap between pin and hole, mm per side (0.2 to 0.3 is the sweet spot)
    "small_clearance": 0.12,    # ...on small knuckles (3 mm barrel or less): more than about 0.14 and they split apart in use
    "bore_comp": 0.10,      # extra on the hole's diameter: a hole printed lying on its side comes out squashed, not round
    "barrel_wall": 0.8,     # plastic around the hole, mm (two lines of a 0.4 mm nozzle)
    "side_gap": 0.4,        # air gap between one knuckle and the next along the pin, mm
    "leaf_gap": 0.4,        # air gap between a knuckle and the edge of the panel opposite, mm
    "two_stage_over": 30.0,     # hinges longer than this get a tight fit only near each knuckle's ends...
    "bearing_clearance": 0.12,  # ...this tight, mm per side (0.10 to 0.15)...
    "relief_clearance": 0.35,   # ...and this loose through the middle, so it can't bind (0.3 to 0.4)
    "bearing_len": 2.5,     # length of each tight section, mm
    "stop": 110.0,          # the door cannot open further than this, degrees
}
SMALL_BARREL = 3.0          # knuckles this size or smaller count as small
MIN_PIN_D = 1.5             # a pin thinner than this snaps
TALL_KNUCKLES = 60.0        # doors taller than this get 5 knuckles instead of 3
TALL_DOOR = 80.0            # doors taller than this should use the separate-pin hinge


@dataclass
class Hinge:
    """The hinge as CAD solids, lying flat ready to print. The pin runs along Y from 0 to `length`,
    at X = 0. The fixed panel is on the -X side and the moving panel (the door) on the +X side;
    both lie on the bed, from Z = 0 up to `thickness`. Their edges nearest the hinge must stop at
    X = -reach and X = +reach (see dims["reach"])."""
    fixed: object            # add to the fixed panel: its knuckles, with the pin
    moving: object           # add to the door: its knuckles, with the holes
    relief: object           # cut from the fixed panel: the slope the door stops against
    dims: dict               # every derived size, and plain-English notes


def choose_knuckles(length):
    return 5 if length > TALL_KNUCKLES else 3


def sizes(length, thickness, barrel_d, knuckles, clearance, small_clearance, bore_comp, barrel_wall, side_gap,
          leaf_gap, two_stage_over, bearing_clearance, relief_clearance, bearing_len, stop, clearance_given=False):
    """Work out every derived size and check the numbers make a hinge that can exist.
    Raises ValueError with a plain-English reason if they don't."""
    notes = []
    n = int(knuckles) or choose_knuckles(length)
    if n < 3 or n % 2 == 0:
        raise ValueError("A hinge needs an odd number of knuckles (3, 5 or 7), so the pin is held at both ends.")
    if barrel_d < 2:
        raise ValueError("The knuckles are too small to print (under 2 mm).")
    if thickness < 1.2:
        raise ValueError("The panels are too thin for a hinge (under 1.2 mm).")
    if not 20 <= stop <= 175:
        raise ValueError("The stop angle should be between 20 and 175 degrees.")
    small = barrel_d <= SMALL_BARREL + 1e-9
    if small and not clearance_given:
        clearance = small_clearance
    if clearance <= 0:
        raise ValueError("The clearance must be more than 0, or the pin fuses to the knuckles.")
    if small:
        notes.append(f"Warning: these are small knuckles ({barrel_d:g} mm). They use a tighter air gap of {clearance:g} mm; "
                     "with more than about 0.14 mm a hinge this small splits apart in use.")
        if clearance > 0.14 + 1e-9:
            notes.append(f"Warning: {clearance:g} mm is more air gap than small knuckles can take (0.10 to 0.14 mm).")
    two_stage = length > two_stage_over
    tight = bearing_clearance if two_stage else clearance
    # the pin is what is left inside the barrel after its wall, the air gap (at its loosest) and the hole allowance
    pin_d = barrel_d - 2 * barrel_wall - 2 * (relief_clearance if two_stage else clearance) - bore_comp
    if pin_d < 0.8:
        raise ValueError(f"A {barrel_d:g} mm knuckle leaves no room for a pin. Use a bigger barrel.")
    if pin_d < MIN_PIN_D:
        notes.append(f"Warning: the pin is only {pin_d:.1f} mm thick and will snap easily. A bigger barrel gives a stronger pin.")
    knuckle_len = (length - (n - 1) * side_gap) / n
    if knuckle_len < 3:
        raise ValueError(f"{n} knuckles don't fit in {length:g} mm: each would be under 3 mm long. Use fewer knuckles or a longer hinge.")
    if two_stage and knuckle_len < 2 * bearing_len + 1.5:
        two_stage, tight = False, clearance               # knuckles too short to have a loose middle
        pin_d = barrel_d - 2 * barrel_wall - 2 * clearance - bore_comp
    if length > TALL_DOOR:
        notes.append(f"Warning: this door is over {TALL_DOOR:g} mm tall. A print-in-place hinge this long is easy to snap by yanking the door. "
                     "The stronger separate-pin hinge is the right one here; it isn't built yet.")
    radius = max(barrel_d, thickness) / 2                   # the knuckle's outer radius: never thinner than the panel
    reach = radius + leaf_gap
    return {
        "length": length, "thickness": thickness, "barrel_d": barrel_d, "knuckles": n, "knuckle_len": knuckle_len,
        "clearance": clearance, "two_stage": two_stage, "tight": tight, "relief": relief_clearance if two_stage else tight,
        "pin_d": pin_d, "bore_d": pin_d + 2 * tight + bore_comp,
        "bore_relief_d": pin_d + 2 * (relief_clearance if two_stage else tight) + bore_comp,
        "bore_comp": bore_comp, "side_gap": side_gap, "leaf_gap": leaf_gap, "bearing_len": bearing_len,
        "radius": radius, "axis_z": radius, "reach": reach, "stop": stop, "small": small, "notes": notes,
    }


def knuckle_hinge(length=DEFAULTS["length"], thickness=DEFAULTS["thickness"], barrel_d=DEFAULTS["barrel_d"],
                  knuckles=DEFAULTS["knuckles"], clearance=None, small_clearance=DEFAULTS["small_clearance"],
                  bore_comp=DEFAULTS["bore_comp"], barrel_wall=DEFAULTS["barrel_wall"], side_gap=DEFAULTS["side_gap"],
                  leaf_gap=DEFAULTS["leaf_gap"], two_stage_over=DEFAULTS["two_stage_over"],
                  bearing_clearance=DEFAULTS["bearing_clearance"], relief_clearance=DEFAULTS["relief_clearance"],
                  bearing_len=DEFAULTS["bearing_len"], stop=DEFAULTS["stop"]) -> Hinge:
    """Build the hinge as exact CAD solids."""
    from build123d import Align, Axis, Box, Cylinder, Pos, Rot
    d = sizes(length, thickness, barrel_d, knuckles, DEFAULTS["clearance"] if clearance is None else clearance,
              small_clearance, bore_comp, barrel_wall, side_gap, leaf_gap, two_stage_over, bearing_clearance,
              relief_clearance, bearing_len, stop, clearance_given=clearance is not None)
    r, az, reach, n, kl = d["radius"], d["axis_z"], d["reach"], d["knuckles"], d["knuckle_len"]
    low = (Align.CENTER, Align.MIN, Align.CENTER)            # cylinders: lying along Y, starting at y = 0

    def barrel(radius, y0, y1):
        return Pos(0, y0, az) * (Rot(-90, 0, 0) * Cylinder(radius, y1 - y0, align=(Align.CENTER, Align.CENTER, Align.MIN)))

    fixed, moving = barrel(d["pin_d"] / 2, 0, length), None  # the pin, the whole length of the hinge
    for k in range(n):
        y0 = k * (kl + side_gap)
        y1 = y0 + kl
        if k % 2 == 0:                                       # a knuckle of the fixed panel: solid, joined to the pin
            tab = Pos(-reach, y0, 0) * Box(reach, kl, thickness, align=(Align.MIN, Align.MIN, Align.MIN))
            fixed = fixed + barrel(r, y0, y1) + tab
        else:                                                # a knuckle of the door: it turns on the pin
            tab = Pos(0, y0, 0) * Box(reach, kl, thickness, align=(Align.MIN, Align.MIN, Align.MIN))
            piece = barrel(r, y0, y1) + tab
            if d["two_stage"]:                               # tight near the ends, loose through the middle
                bl = d["bearing_len"]
                hole = (barrel(d["bore_d"] / 2, y0 - 0.5, y0 + bl) + barrel(d["bore_relief_d"] / 2, y0 + bl, y1 - bl)
                        + barrel(d["bore_d"] / 2, y1 - bl, y1 + 0.5))
            else:
                hole = barrel(d["bore_d"] / 2, y0 - 0.5, y1 + 0.5)
            piece = piece - hole
            moving = piece if moving is None else moving + piece

    # the stop: the space the door (and its knuckles' tabs) sweeps into when it is opened as far as it may go
    swing = Axis((0, 0, az), (0, 1, 0))
    far = reach + 6 * max(thickness, r * 2)
    door_edge = Pos(reach, -1, 0) * Box(far, length + 2, thickness, align=(Align.MIN, Align.MIN, Align.MIN))
    relief = door_edge.rotate(swing, -stop)
    for k in range(1, n, 2):
        y0 = k * (kl + side_gap)
        tab_swept = Pos(0, y0 - side_gap / 2, 0) * Box(far, kl + side_gap, thickness, align=(Align.MIN, Align.MIN, Align.MIN))
        relief = relief + tab_swept.rotate(swing, -stop)
    # the fixed knuckles' own tabs must give way to the opened door too
    tabs_only = None
    for k in range(0, n, 2):
        y0 = k * (kl + side_gap)
        tab = Pos(-reach, y0, 0) * Box(reach, kl, thickness, align=(Align.MIN, Align.MIN, Align.MIN))
        tabs_only = tab if tabs_only is None else tabs_only + tab
    bitten = tabs_only & door_edge.rotate(swing, -stop)
    if bitten is not None and bitten.volume > 1e-9:
        fixed = fixed - door_edge.rotate(swing, -stop)
        fixed = fixed + barrel(d["pin_d"] / 2, 0, length)   # (the pin is never touched: it is inside the knuckles)
        for k in range(0, n, 2):
            y0 = k * (kl + side_gap)
            fixed = fixed + barrel(r, y0, y0 + kl)
    return Hinge(fixed, moving, relief, d)


build = knuckle_hinge


def swung(shape, dims, degrees):
    """The door (or its knuckles) turned on the pin by this many degrees, opening upwards off the bed."""
    from build123d import Axis
    return shape.rotate(Axis((0, 0, dims["axis_z"]), (0, 1, 0)), -degrees)


def test_door(width=30.0, height=50.0, thickness=DEFAULTS["thickness"], frame=8.0, gap=0.5, **hinge):
    """One small door in a frame, lying flat ready to print: the frame all the way round, the door inside it,
    joined down one side by the hinge. Returns (frame, door, dims). The hinge pin runs along Y at X = 0."""
    from build123d import Align, Box, Pos
    if width < 8 or height < 12:
        raise ValueError("The test door should be at least 8 mm wide and 12 mm tall.")
    if frame < 3:
        raise ValueError("The frame around the door should be at least 3 mm wide.")
    h = knuckle_hinge(length=height, thickness=thickness, **hinge)
    d = h.dims
    reach = d["reach"]
    flat = (Align.MIN, Align.MIN, Align.MIN)
    door = Pos(reach, 0, 0) * Box(width, height, thickness, align=flat) + h.moving
    outer = Pos(-reach - frame, -gap - frame, 0) * Box(frame + 2 * reach + width + gap + frame, height + 2 * gap + 2 * frame, thickness, align=flat)
    opening = Pos(-reach, -gap, -1) * Box(2 * reach + width + gap, height + 2 * gap, thickness + 2, align=flat)
    frame_solid = (outer - opening) - h.relief + h.fixed
    size = [frame + 2 * reach + width + gap + frame, height + 2 * gap + 2 * frame, max(thickness, 2 * d["radius"])]
    dims = {**d, "door_w": width, "door_h": height, "frame": frame, "gap": gap,
            "size": [round(s, 2) for s in size], "origin": [-reach - frame, -gap - frame, 0.0]}
    return frame_solid, door, dims


def self_test():
    """Build a small door and check it is a real hinge: free to turn, captive, and stopped at the right angle."""
    frame, door, d = test_door()
    for name, shape in (("frame", frame), ("door", door)):
        assert shape.is_valid and len(shape.solids()) == 1, f"the {name} is not one valid solid"
    assert d["knuckles"] == 3 and d["knuckles"] % 2 == 1
    shared = frame & door
    assert shared is None or shared.volume < 1e-6, "the door overlaps the frame"
    air = frame.distance_to(door)
    expected = d["tight"] + d["bore_comp"] / 2                # the tightest place is the pin in its hole
    assert abs(air - expected) < 0.02, f"air gap is {air:.3f} mm, expected {expected:.3f}"
    assert abs(d["bore_d"] - (d["pin_d"] + 2 * d["tight"] + d["bore_comp"])) < 1e-9
    assert abs(frame.bounding_box().min.Z) < 1e-6 and abs(door.bounding_box().min.Z) < 1e-6, "it must lie flat on the bed"
    for angle in (30, 60, 90, d["stop"] - 1):                 # it opens freely all the way to the stop...
        hit = frame & swung(door, d, angle)
        assert hit is None or hit.volume < 1e-3, f"the door jams at {angle:g} degrees"
    hit = frame & swung(door, d, d["stop"] + 8)               # ...and no further
    assert hit is not None and hit.volume > 0.05, "nothing stops the door past its limit"
    long = knuckle_hinge(length=70.0)                         # a taller door: 5 knuckles, tight ends and a loose middle
    assert long.dims["knuckles"] == 5 and long.dims["two_stage"] and long.dims["bore_relief_d"] > long.dims["bore_d"]
    tiny = knuckle_hinge(length=20.0, thickness=3.0, barrel_d=3.0)
    assert tiny.dims["clearance"] == 0.12 and any("small knuckles" in n for n in tiny.dims["notes"])
    try:
        knuckle_hinge(knuckles=4)
    except ValueError:
        pass
    else:
        raise AssertionError("an even number of knuckles should be refused")
    return (f"{d['knuckles']} knuckles, {d['barrel_d']:g} mm barrel, {d['pin_d']:.2f} mm pin in a {d['bore_d']:.2f} mm hole "
            f"(air gap {air:.2f} mm), opens to {d['stop']:g} degrees")
