"""Hinged doors printed in place inside a wall's doorway."""
from __future__ import annotations

from dataclasses import dataclass

KEYWORD = "hinged_door"      # the word used in a recipe:  type: hinged_door

NOTE = """\
HINGED DOOR IN A WALL. A door that fills a doorway cut in a wall panel and is printed in the
same print as the wall, lying flat, already hinged: it comes off the bed ready to open. A
plain doorway gets one door; a stable half-door doorway gets two, one above the other, each
on its own hinge so the top can open while the bottom stays shut. The hinge is the
print-in-place knuckle hinge, so the same rules apply (odd number of knuckles, a stop at 110
degrees). An optional catch keeps each door shut: a small ridge on the door frame sits in a
groove in the door's free edge, and that edge is cut loose as a springy strip so it can
flick past the ridge when the door is pushed. The doors start just above the floor, so the
floor panel's edge can pass under them. Use it for stable doors, house doors and gates.
"""

# Every number a door is built from, apart from the hinge's own (see knuckle_hinge.py).
DEFAULTS = {
    "gap": 0.5,             # air between the door and the doorway all round, mm
    "catch": 0.5,           # how far the catch ridge overlaps the door's edge, mm (the calibrated "catch" number)
    "bump_len": 5.0,        # length of the catch ridge, mm
    "arm_len": 16.0,        # length of the springy strip on the door's free edge, mm
    "arm_extra": 1.2,       # plastic left in that strip behind the groove, mm
    "relief_w": 1.0,        # width of the slot that frees the strip, mm
    "tip": 1.5,             # distance from the strip's free end to the ridge, mm
}
MIN_LEAF_W, MIN_LEAF_H = 8.0, 12.0     # a door smaller than this can't carry a hinge
SIDES = ("left", "right")
MAX_STRETCH = 1.5           # percent: a springy strip bent further than this may crack in PLA
FINGER_MM = 5.0             # a gap that opens wider than this at the hinge could take a small finger


@dataclass
class Doors:
    """The doors for one doorway, in the wall panel's own flat position (outside face up).
    The door opens upwards off the bed, which is outwards once the wall is stood up."""
    leaves: list             # one CAD solid per door
    add: object              # add to the wall: the fixed knuckles with their pins, and the catch ridges
    cut: object              # cut from the wall first: the slopes the doors stop against
    dims: dict               # every derived size; dims["leaves"] has one entry per door


def _prism(points, y0, y1):
    """A shape with this outline in X and Z, running along Y from y0 to y1."""
    from build123d import Plane, Polygon, Pos, extrude
    return Pos(0, y1, 0) * extrude(Plane.XZ * Polygon(*points, align=None), amount=y1 - y0)


def doors(kind, x, w, h, thickness=4.0, sill=4.15, side="left", catch=True, catch_h=DEFAULTS["catch"], gap=DEFAULTS["gap"],
          bump_len=DEFAULTS["bump_len"], arm_len=DEFAULTS["arm_len"], arm_extra=DEFAULTS["arm_extra"],
          relief_w=DEFAULTS["relief_w"], tip=DEFAULTS["tip"], hinge=None) -> Doors:
    """Build the doors for a doorway `w` wide and `h` high whose left side is `x` from the wall's left edge.
    kind    door (one door) or half_door (two, one above the other)
    sill    how far up from the wall's bottom edge the floor reaches: the doors start just above it
    side    which side of the doorway the hinges are on, seen from outside: left or right
    hinge   settings passed on to the knuckle hinge
    Raises ValueError with a plain reason if the doorway is too small."""
    from build123d import Align, Box, Plane, Pos
    from mechanisms import knuckle_hinge as kh
    if kind not in ("door", "half_door"):
        raise ValueError("Only a door or a stable half-door opening can have hinged doors.")
    if side not in SIDES:
        raise ValueError("The hinge side should be left or right.")
    t, low = thickness, (Align.MIN, Align.MIN, Align.MIN)
    y_lo, y_hi = sill + gap, h - gap
    if kind == "door":
        spans = [(y_lo, y_hi)]
    else:
        mid = (y_lo + y_hi) / 2
        spans = [(y_lo, mid - gap / 2), (mid + gap / 2, y_hi)]
    sign = 1 if side == "left" else -1
    leaves, add, cut, info, notes = [], None, None, [], []
    for n, (y0, y1) in enumerate(spans):
        length = y1 - y0
        if length < MIN_LEAF_H:
            raise ValueError(f"The doorway is too low for {'two half-doors' if kind == 'half_door' else 'a door'}: "
                             f"each would be under {MIN_LEAF_H:g} mm tall. Make the opening taller.")
        chosen = dict(hinge or {})
        if not chosen.get("knuckles"):                        # enough knuckles that no pin crosses more than about 15 mm of air
            chosen["knuckles"] = 3 if length <= 46.0 else 5 if length <= 77.0 else 7
        hg = kh.knuckle_hinge(length=length, thickness=t, **chosen)
        d = hg.dims
        reach = d["reach"]
        lw = w - 2 * reach - gap                              # the door's width, from its hinge to its free edge
        if lw < MIN_LEAF_W:
            raise ValueError(f"The doorway is too narrow for a hinged door: the door would be under {MIN_LEAF_W:g} mm wide. Make the opening wider.")
        leaf = Pos(reach, 0, 0) * Box(lw, length, t, align=low) + hg.moving
        fixed, relief = hg.fixed, hg.relief
        xe, xf = reach + lw, reach + lw + gap                 # the door's free edge, and the doorway's edge facing it
        caught = None
        if catch:
            a = gap + catch_h                                 # how far the ridge stands out from the doorway's edge
            arm_t = a + arm_extra
            arm = min(arm_len, length - 5.0)
            if a > t / 2 - 0.3:
                raise ValueError(f"A {catch_h:g} mm catch is too tall for a wall {t:g} mm thick. Use a lower catch or a thicker wall.")
            if arm < 10.0 or lw < arm_t + relief_w + 5.0:
                notes.append("A door this small has no room for a catch, so it has none.")
            else:
                yc = length - tip - bump_len / 2              # the ridge sits near the free end of the springy strip
                ridge = _prism([(xf + 0.5, t / 2 - a - 0.5), (xf + 0.5, t / 2 + a + 0.5), (xf - a, t / 2)], yc - bump_len / 2, yc + bump_len / 2)
                ridge = ridge & (Pos(xf - a - 1, yc - bump_len, 0) * Box(a + 1.5, 2 * bump_len, t, align=low))
                groove = _prism([(xe + 1, t / 2 - a - 1), (xe + 1, t / 2 + a + 1), (xe - a, t / 2)],
                                yc - bump_len / 2 - gap, yc + bump_len / 2 + gap)
                slot = Pos(xe - arm_t - relief_w, length - arm, -1) * Box(relief_w, arm + 1, t + 2, align=low)
                leaf = leaf - groove - slot
                fixed = fixed + ridge
                caught = {"height": catch_h, "arm_len": round(arm, 2), "arm_t": round(arm_t, 2),
                          "stretch": round(150.0 * arm_t * catch_h / arm ** 2, 2), "at_y": round(y0 + yc, 2)}
                if caught["stretch"] > MAX_STRETCH:
                    notes.append(f"The catch's springy strip bends by about {caught['stretch']:.1f} percent each time the door clicks shut, "
                                 f"which may crack it in time (the limit used is {MAX_STRETCH:g}). A lower catch bends it less.")
        if sign < 0:                                          # hinges on the right: the same shapes, mirrored
            leaf, fixed, relief = leaf.mirror(Plane.YZ), fixed.mirror(Plane.YZ), relief.mirror(Plane.YZ)
        px = x + reach if sign > 0 else x + w - reach         # where the pin is, measured across the wall
        at = Pos(px, y0, 0)
        leaves.append(at * leaf)
        add = at * fixed if add is None else add + at * fixed
        cut = at * relief if cut is None else cut + at * relief
        notes += [m for m in d["notes"] if m not in notes]
        info.append({"axis_x": px, "axis_z": d["axis_z"], "sign": sign, "y": [round(y0, 3), round(y1, 3)], "width": round(lw, 2),
                     "height": round(length, 2), "catch": caught, "knuckles": d["knuckles"], "knuckle_len": d["knuckle_len"],
                     "pin_d": d["pin_d"], "tight": d["tight"], "bore_comp": d["bore_comp"], "two_stage": d["two_stage"],
                     "relief": d["relief"], "clearance": d["clearance"], "barrel_d": d["barrel_d"], "stop": d["stop"], "reach": reach})
    return Doors(leaves, add, cut, {"kind": kind, "side": side, "gap": gap, "leaves": info, "notes": notes,
                                   "opening": [x, 0.0, w, h], "sill": sill})


build = doors


def swung(leaf, entry, degrees):
    """One door (CAD solid) opened by this many degrees, upwards off the bed."""
    from build123d import Axis
    return leaf.rotate(Axis((entry["axis_x"], 0, entry["axis_z"]), (0, 1, 0)), -degrees * entry["sign"])


def in_wall(wall, made: Doors):
    """The wall panel with a set of doors fitted: the stop slopes cut, the knuckles and catch ridges added."""
    return (wall - made.cut) + made.add


def self_test():
    """Put two half-doors into a wall and check they are free, open, stop, and are held shut by their catches."""
    from mechanisms import edge_connector as ec
    wall, wd = ec.panel(96.0, 64.0, openings=[("half_door", 34.0, 0.0, 30.0, 52.0)])
    for side in SIDES:
        made = doors("half_door", 34.0, 30.0, 52.0, side=side)
        fitted = in_wall(wall, made)
        assert fitted.is_valid and len(fitted.solids()) == 1, "the wall with its knuckles is not one solid"
        assert len(made.leaves) == 2 and all(l.is_valid and len(l.solids()) == 1 for l in made.leaves)
        assert abs(fitted.bounding_box().min.Z) < 1e-6 and abs(fitted.bounding_box().max.Z - 4) < 1e-6, "the hinge must stay inside the wall's thickness"
        for leaf, e in zip(made.leaves, made.dims["leaves"]):
            hit = fitted & leaf
            assert hit is None or hit.volume < 1e-6, "a door overlaps the wall as printed"
            air = fitted.distance_to(leaf)
            assert abs(air - (e["tight"] + e["bore_comp"] / 2)) < 0.02, f"air gap is {air:.3f} mm"
            assert e["catch"] is not None and e["catch"]["stretch"] < MAX_STRETCH
            hit = fitted & swung(leaf, e, 1.5)                # nudged open: the catch ridge is in the way
            assert hit is not None and hit.volume > 0.005, "the catch does not hold the door"
            for angle in (30, 60, 90, e["stop"] - 1):
                hit = fitted & swung(leaf, e, angle)
                assert hit is None or hit.volume < 1e-3, f"the door jams at {angle:g} degrees"
            hit = fitted & swung(leaf, e, e["stop"] + 8)
            assert hit is not None and hit.volume > 0.05, "nothing stops the door past its limit"
        both = made.leaves[0] & made.leaves[1]
        assert both is None or both.volume < 1e-6
    plain = doors("door", 34.0, 30.0, 52.0, catch=False)
    assert len(plain.leaves) == 1 and plain.dims["leaves"][0]["catch"] is None
    hit = in_wall(wall, plain) & swung(plain.leaves[0], plain.dims["leaves"][0], 1.5)
    assert hit is None or hit.volume < 1e-3, "a door with no catch should swing freely from the start"
    for bad in ({"kind": "window"}, {"w": 10.0}, {"h": 20.0}, {"catch_h": 1.6}):
        try:
            doors(**{"kind": "half_door", "x": 34.0, "w": 30.0, "h": 52.0, **bad})
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} should have been refused")
    e = made.dims["leaves"][0]
    return (f"two half-doors {e['width']:g} x {e['height']:g} mm in a 30 x 52 mm doorway, {e['knuckles']} knuckles each, "
            f"catch {e['catch']['height']:g} mm on a {e['catch']['arm_len']:g} mm springy strip")
