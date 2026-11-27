"""Doors that open on pop-in pins, for dollhouse walls and furniture (research/dollhouse-tutorials.md, 21 November 2026).

The way most printed dollhouse doors hang: a flat door with a short pin at the top and the bottom of its hinge edge. Here it is
a lift-off hinge, so nothing has to bend:

  the top pin goes up into a deep hole; the bottom pin drops into a shallow one. Lift the door, swing its foot in, let it
  drop: gravity holds it, and it lifts off again for play. The gap over the door's top is just enough to lift it that far;
  the pins are octagons as thick as the door (flat underneath, 45 degree sides), so the door prints flat with no supports;
  the hinge edge is bevelled to a point round the pin, so it never rubs the frame as it swings;
  a stop behind the door (a 45 degree strip, or a lip in a wall) keeps it from swinging the wrong way;
  a 0.4 mm bump on the door's free edge clicks into a dimple in the frame, so it stays shut.

Gaps never scale: 0.3 mm round the door's sides (or the drawers' gap), 0.5 mm under it, the pin holes 0.4 mm bigger than the pins.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

M = manifold3d.Manifold
CS = manifold3d.CrossSection
OCT = 1.0 / math.cos(math.radians(22.5))      # an octagon's corner-to-corner over its flats
HOLE_EXTRA = 0.4                              # pin holes are this much bigger across than the pin's corners
UNDER = 0.5                                   # gap under a door
BUMP, DIMPLE = 0.4, 0.65                      # the click: a bump this proud, in a dimple this deep (radius)
STOP = 1.0                                    # stop strips: this wide and deep


def pins_for(k):
    """Pin lengths for a scale (1 = 7.5 cm figures): (top, bottom, lift). The top pin is the long one."""
    top = min(2.0, max(1.2, 1.6 * k))
    bottom = round(0.6 * top, 2)
    return top, bottom, bottom + 0.3


def hole_d(t):
    return t * OCT + HOLE_EXTRA


def octagon(t):
    """A pin's cross-section, as thick as the door: flats top and bottom, 45 degree sides."""
    return CS.circle(t / 2 * OCT, 8).rotate(22.5)


def along_y(cs, y0, y1):
    """A flat shape drawn in (x, z), run along y from y0 to y1."""
    solid = cs.extrude(y1 - y0)
    m = np.array([[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0]], dtype=float)     # (a, b, c) -> (a, y1 - c, b)
    return solid.transform(m)


def leaf(outline, t, pins, pull=None, bump=True, k=1.0, handle=False):
    """A door, lying the way it prints: x across from its hinge edge (x = 0) to its free edge, y up, z through it (0 is the
    inside face, on the bed; t the outside face, up). outline: the door's shape in (x, y), its foot at y = 0.
    The pivot is at x = t/2, z = t/2. Returns (solid, info)."""
    top_len, bottom_len, _ = pins
    xb = outline.bounds()
    h = xb[3] - xb[1]
    body = outline.extrude(t)
    # bevel the hinge edge to a point at mid-thickness, so the whole edge stays within t/2 of the pivot as it swings
    tri_up = CS([[(-0.02, t / 2), (t / 2, t + 0.02), (-0.02, t + 0.02)]])
    tri_dn = CS([[(-0.02, t / 2), (-0.02, -0.02), (t / 2, -0.02)]])
    body = body - along_y(tri_up + tri_dn, xb[1] - 1, xb[3] + 1)
    # where the top pin stands: the door's top over the pin's width
    strip = outline ^ CS.square((t, h + 10)).translate((0, xb[1] - 5))
    sb = strip.bounds()
    probe = [(outline ^ CS.square((0.05, h + 10)).translate((x - 0.025, xb[1] - 5))).bounds()[3] for x in (0.02, t / 2, t - 0.02)]
    top_lo, top_hi = min(probe), max(probe)
    pin = octagon(t).translate((t / 2, t / 2))
    body = body + along_y(pin, top_lo - 0.5, top_hi + top_len) + along_y(pin, -bottom_len, 0.5)
    # the free edge, at mid-height
    ym = xb[1] + h * 0.45
    row = outline ^ CS.square((xb[2] + 10, 0.1)).translate((-5, ym - 0.05))
    x_free = row.bounds()[2]
    if bump:
        body = body + M.sphere(BUMP + 0.05, 24).translate((x_free - 0.05, ym, t / 2))
    hole = None
    if pull == "groove":                         # a finger hole through the door
        d = max(3.0, 3.2 * k)
        hole = (x_free - max(2.5, 0.18 * (x_free - t)), ym + h * 0.08)
        body = body - M.cylinder(t + 2, d / 2, d / 2, 32).translate((hole[0], hole[1], -1))
    elif pull in ("knob", "filament"):
        d = 1.9 if pull == "filament" else 1.8
        hole = (x_free - max(2.5, 0.18 * (x_free - t)), ym + h * 0.08)
        body = body - M.cylinder(t + 2, d / 2, d / 2, 24).translate((hole[0], hole[1], -1))
    elif pull == "house_knob":                   # a round knob on the outside face
        d = max(2.4, 3.0 * k)
        hole = (x_free - max(3.0, 0.16 * (x_free - t)), ym)
        body = body + M.cylinder(max(1.2, 1.6 * k), d / 2, d / 2 * 0.85, 32).translate((hole[0], hole[1], t - 0.01))
    if handle:                                   # a fridge handle: a bar standing on the outside face by the free edge
        hb = max(1.6, 1.6 * k)
        bar = CS.square((hb, h * 0.5)).translate((x_free - 2.0 * k - hb, xb[1] + h * 0.25))
        body = body + bar.extrude(max(1.6, 2.0 * k)).translate((0, 0, t - 0.01))
    return body, {"t": t, "pivot": (t / 2, t / 2), "top": top_hi, "x_free": x_free, "bump_y": ym, "h": h, "pull_at": hole, "handle": handle}


def swing(door_at, obstacle, most=120.0, step=5.0):
    """How far a door opens before it touches the obstacle: door_at(angle) gives the door turned that far."""
    a = 0.0
    while a + step <= most:
        if (door_at(a + step) ^ obstacle).volume() > 0.001:
            return a
        a += step
    return a


def rot_about_z(angle, cx, cy):
    """Turn about an upright line through (cx, cy), counter-clockwise seen from above, `angle` degrees: a 3 x 4 move."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s, 0, cx - c * cx + s * cy], [s, c, 0, cy - s * cx - c * cy], [0, 0, 1, 0]], dtype=float)
