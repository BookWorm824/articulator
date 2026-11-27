"""Wheel generator."""
from __future__ import annotations

import math

KEYWORD = "wheel"         # the word used in a recipe

NOTE = """\
WHEEL. A toy wheel with a choice of tyre: smooth, grooved (rings round the tyre, like a road
tyre) or lug (chunky bars across it, like a tractor). The outer face can have a shallow round
recess, the hubcap recess, which can be printed in a second colour or filled with a separate
hubcap disc. The hole through the middle is made for one of two axles. A round hole, a little
bigger than the axle, is for wheels printed in place that spin on a fixed axle. A D-shaped hole,
a snug fit, is for snap-on wheels that are pushed onto a separate axle and turn with it. Wheels
on their own print lying flat, which makes them round and strong.
"""

# Every number the wheel is built from. Nothing else is hidden in the code below.
DEFAULTS = {
    "d": 16.0,              # wheel diameter, mm
    "width": 8.0,           # wheel width, mm
    "tread": "smooth",      # smooth, grooved or lug
    "bore_d": 4.8,          # diameter of the hole through the middle, mm
    "bore": "round",        # round (spins on a fixed axle) or d (pushed onto a D-shaped axle)
    "bore_flat": 0.5,       # how much of a D-shaped hole's circle is cut off by its flat, mm
    "hubcap": True,         # a shallow round recess in the outer face
    "hub_d": 0.0,           # recess diameter, mm (0 = 60% of the wheel)
    "hub_depth": 0.8,       # recess depth, mm
    "hub_ring": 0.0,        # height of a raised ring round the hole on the inner face, so only that rubs the chassis, mm
    "chamfer": 0.6,         # the tyre's edges are sloped off by this much, mm
    "grooves": 2,           # grooved tyre: how many rings
    "groove_w": 1.0,        # grooved tyre: width of each ring, mm
    "groove_depth": 0.7,    # grooved tyre: depth of each ring, mm
    "lug_h": 1.0,           # lug tyre: how far the bars stand up, mm
    "lug_w": 2.2,           # lug tyre: width of each bar, mm
    "lug_every": 6.0,       # lug tyre: roughly one bar every this many mm round the tyre
}
TREADS = ["smooth", "grooved", "lug"]
MIN_RIM = 2.0               # plastic that must be left between the hole and the tyre, mm


def sizes(d, width, tread, bore_d, bore, bore_flat, hubcap, hub_d, hub_depth, hub_ring, chamfer,
          grooves, groove_w, groove_depth, lug_h, lug_w, lug_every):
    """Work out every derived size and check the numbers make a wheel that can exist.
    Raises ValueError with a plain-English reason if they don't."""
    if tread not in TREADS:
        raise ValueError(f"I don't know the tyre style '{tread}'. The styles are: {', '.join(TREADS)}.")
    if bore not in ("round", "d"):
        raise ValueError("The hole should be 'round' or 'd'.")
    if d < 6 or width < 3:
        raise ValueError("The wheel is too small to print: it should be at least 6 mm across and 3 mm wide.")
    deepest = groove_depth if tread == "grooved" else lug_h if tread == "lug" else 0.0
    if d / 2 - deepest - bore_d / 2 < MIN_RIM:
        raise ValueError(f"A {d:g} mm wheel is too small for a {bore_d:g} mm hole: there must be at least {MIN_RIM:g} mm of wheel around it.")
    hub = hub_d or round(0.6 * d, 1)
    if hubcap:
        hub = min(hub, d - 2 * deepest - 2 * 1.2)           # leave a rim of tyre round the recess
        if hub < bore_d + 1.0 or hub_depth > width - 1.5:
            raise ValueError("The hubcap recess doesn't fit this wheel. Make the wheel bigger or turn the recess off.")
    n_lugs = max(6, int(round(math.pi * d / lug_every / 2)) * 2) if tread == "lug" else 0
    return {
        "d": d, "width": width, "tread": tread, "bore_d": bore_d, "bore": bore, "bore_flat": bore_flat,
        "hubcap": bool(hubcap), "hub_d": hub if hubcap else 0.0, "hub_depth": hub_depth if hubcap else 0.0,
        "hub_ring": hub_ring, "chamfer": min(chamfer, width / 4), "grooves": grooves if tread == "grooved" else 0,
        "groove_w": groove_w, "groove_depth": groove_depth, "lugs": n_lugs, "lug_h": lug_h, "lug_w": lug_w,
        "bore_len": width + hub_ring - (hub_depth if hubcap else 0.0),      # how long the hole is, hub ring to recess floor
    }


def wheel(d=DEFAULTS["d"], width=DEFAULTS["width"], tread=DEFAULTS["tread"], bore_d=DEFAULTS["bore_d"], bore=DEFAULTS["bore"],
          bore_flat=DEFAULTS["bore_flat"], hubcap=DEFAULTS["hubcap"], hub_d=DEFAULTS["hub_d"], hub_depth=DEFAULTS["hub_depth"],
          hub_ring=DEFAULTS["hub_ring"], chamfer=DEFAULTS["chamfer"], grooves=DEFAULTS["grooves"], groove_w=DEFAULTS["groove_w"],
          groove_depth=DEFAULTS["groove_depth"], lug_h=DEFAULTS["lug_h"], lug_w=DEFAULTS["lug_w"], lug_every=DEFAULTS["lug_every"]):
    """Build one wheel as an exact CAD solid, lying flat: its axle runs straight up (Z), its inner face is at
    Z = 0 and its outer face, with the hubcap recess, is on top. Returns (solid, dims)."""
    from build123d import Align, Axis, Box, Cylinder, Plane, Polygon, Pos, Rot, revolve
    s = sizes(d, width, tread, bore_d, bore, bore_flat, hubcap, hub_d, hub_depth, hub_ring, chamfer,
              grooves, groove_w, groove_depth, lug_h, lug_w, lug_every)
    r, c = d / 2, s["chamfer"]
    up = (Align.CENTER, Align.CENTER, Align.MIN)

    def spun(outline):
        return revolve(Plane.XZ * Polygon(*outline, align=None), Axis.Z, 360)

    core_r = r - s["lug_h"] if tread == "lug" else r
    body = spun([(0, 0), (core_r - c, 0), (core_r, c), (core_r, width - c), (core_r - c, width), (0, width)])
    if tread == "grooved":
        for k in range(s["grooves"]):
            z = width * (k + 1) / (s["grooves"] + 1)
            body = body - spun([(r - groove_depth, z - groove_w / 2), (r + 1, z - groove_w / 2),
                                (r + 1, z + groove_w / 2), (r - groove_depth, z + groove_w / 2)])
    if tread == "lug":
        lugs = None
        for k in range(s["lugs"]):                           # bars across the tyre, alternately from one edge and the other
            z0 = 0.0 if k % 2 == 0 else width * 0.4
            bar = Pos(core_r - 0.3, 0, z0) * Box(lug_h + 0.6, lug_w, width * 0.6, align=(Align.MIN, Align.CENTER, Align.MIN))
            bar = Rot(0, 0, k * 360 / s["lugs"]) * bar
            lugs = bar if lugs is None else lugs + bar
        body = body + (lugs & Cylinder(r, width, align=up))  # trimmed round, so the wheel is still its full size
    if s["hub_ring"] > 0:                                    # a raised ring round the hole on the inner face
        body = body + Pos(0, 0, -s["hub_ring"]) * Cylinder(bore_d / 2 + 2.0, s["hub_ring"] + 0.1, align=up)
    hole = Pos(0, 0, -s["hub_ring"] - 1) * Cylinder(bore_d / 2, width + s["hub_ring"] + 2, align=up)
    if bore == "d":                                          # a flat on one side keys the wheel to its axle
        keep = Pos(0, bore_flat, -s["hub_ring"] - 2) * Box(bore_d + 2, bore_d, width + s["hub_ring"] + 4, align=up)
        hole = hole & keep
    body = body - hole
    if s["hubcap"]:
        body = body - Pos(0, 0, width - s["hub_depth"]) * Cylinder(s["hub_d"] / 2, s["hub_depth"] + 1, align=up)
    return body, s


build = wheel


def hubcap(hub_d, hub_depth, clearance=0.15):
    """A thin disc that pushes into a wheel's hubcap recess, to print in a second colour. Lies flat."""
    from build123d import Align, Cylinder
    if hub_d - 2 * clearance < 3:
        raise ValueError("The hubcap would be too small to print.")
    return Cylinder(hub_d / 2 - clearance, hub_depth, align=(Align.CENTER, Align.CENTER, Align.MIN))


def self_test():
    """Build every tyre style and check each is a real wheel."""
    said = []
    for tread in TREADS:
        w, s = wheel(tread=tread)
        assert w.is_valid and len(w.solids()) == 1, f"the {tread} wheel is not one valid solid"
        box = w.bounding_box()
        assert abs(box.max.X - box.min.X - s["d"]) < 0.05 and abs(box.max.Y - box.min.Y - s["d"]) < 0.05, f"the {tread} wheel is not {s['d']} mm across"
        assert abs(box.min.Z) < 1e-6 and abs(box.max.Z - s["width"]) < 1e-6, f"the {tread} wheel must lie flat"
        said.append(f"{tread} {w.volume / 1000:.2f} cm3")
    smooth, _ = wheel(tread="smooth")
    grooved, _ = wheel(tread="grooved")
    lug, ls = wheel(tread="lug")
    assert grooved.volume < smooth.volume and lug.volume < smooth.volume, "grooves and lugs should take plastic away from a smooth tyre"
    assert ls["lugs"] >= 6 and ls["lugs"] % 2 == 0
    plain, _ = wheel(hubcap=False)
    capped, cs = wheel(hubcap=True)
    recess = plain.volume - capped.volume
    assert abs(recess - math.pi * (cs["hub_d"] / 2) ** 2 * cs["hub_depth"] + math.pi * 2.4 ** 2 * cs["hub_depth"]) < 0.5, "the hubcap recess is the wrong size"
    cap = hubcap(cs["hub_d"], cs["hub_depth"])
    assert cap.is_valid and cap.bounding_box().max.X * 2 < cs["hub_d"], "the hubcap must be smaller than its recess"
    keyed, ks = wheel(bore="d", bore_d=5.3, hub_ring=0.5)
    assert keyed.is_valid and keyed.volume > wheel(bore="round", bore_d=5.3, hub_ring=0.5)[0].volume, "a D-shaped hole removes less than a round one"
    assert abs(keyed.bounding_box().min.Z + 0.5) < 1e-6
    for bad in ({"tread": "knobbly"}, {"d": 4.0}, {"d": 8.0, "bore_d": 6.0}):
        try:
            wheel(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} should have been refused")
    return "16 mm wheels: " + ", ".join(said)
