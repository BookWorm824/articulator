"""Articulator - a hinge with a stop, for knees and elbows. Printed in place, already moving.

Seen from the side, the joint is a round knuckle at the inside of the bend (the back of a knee, the front of an
elbow) and two flat faces meeting at the outside:
  * the upper part keeps two outer knuckles; the lower part gets a middle knuckle between them;
  * cone pins (45 degrees) stand in from the outer knuckles into cone hollows in the middle one, so the limb can't
    pull apart, and a printer copes with them when the pin lies level (nothing is flatter than 45 degrees);
  * the flat faces at the outside of the bend butt together, so it can't bend the wrong way (the stop at straight);
  * at the inside of the bend the upper part makes room for the lower one to fold, up to the bend asked for, and no
    further - that is the second stop.
The knuckle sits as far towards the inside of the bend as it can, so the limb folds a long way without eating into
the upper part.
"""
from __future__ import annotations

import math

import numpy as np
import manifold3d

M = manifold3d.Manifold
SEG = 48
UP = np.array([0.0, 0.0, 1.0])
FRONT = np.array([0.0, -1.0, 0.0])        # models face -Y on the printer
WALL_MM = 1.6                             # the thinnest outer knuckle
STOP_MM = 1.2                             # the narrowest face that stops it bending the wrong way
DEFAULT_BEND = 90.0                       # a knee or elbow folds about this far
MOST_BEND = 150.0
BENDS = {"back": "Bends backwards (a knee)", "front": "Bends forwards (an elbow)", "out": "Lifts out to the side (a shoulder)"}


def directions(axis, bends="back", out=None):
    """The hinge's own directions for a limb running along `axis` (from the upper part to the lower one):
    pin (x), the way it bends is -y, along the limb is z. bends "out" swings away from the model's middle, along `out`
    (level with the bed). Returns (x, y, z) or raises ValueError."""
    z = np.asarray(axis, dtype=float)
    z = z / np.linalg.norm(z)
    if bends == "out":
        want = np.array([1.0, 0.0, 0.0]) if out is None else np.asarray(out, dtype=float) * np.array([1.0, 1.0, 0.0])
        want = want / (np.linalg.norm(want) + 1e-12)
    else:
        want = -FRONT if bends == "back" else FRONT           # where the lower part swings to
    side = want - (want @ z) * z
    if np.linalg.norm(side) < 0.3:                            # the limb points that way itself: bend down (a shoulder: lift up)
        fall = UP if bends == "out" else -UP
        side = fall - (fall @ z) * z
        if np.linalg.norm(side) < 0.3:
            raise ValueError("I can't tell which way this hinge should bend here. Try a ball joint, or turn the cut.")
    side /= np.linalg.norm(side)
    x = np.cross(z, side)                                     # turning about x by a positive angle swings +z towards `side`
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return x, y, z


def sizes(across, through, clearance, bend=DEFAULT_BEND, pin_d=None, gap=0.6):
    """Every size, from the limb's width along the pin (`across`) and its depth in the way it bends (`through`), in mm."""
    g = max(0.2, float(clearance))
    g2 = g * math.sqrt(2.0)
    mid = max(2.4, across / 3.0)                               # the middle knuckle's thickness
    side = (across - mid - 2 * g) / 2                          # each outer knuckle
    if side < WALL_MM:
        mid = across - 2 * g - 2 * WALL_MM
        side = WALL_MM
    knuckle = min(0.4 * through, (through - g - STOP_MM) / 2)
    cone = min(knuckle - g2 - 1.0, mid / 2 + g - g2 - 0.3, 3.0) if pin_d is None else float(pin_d) / 2
    return {"clearance": g, "cone_gap": g2, "mid": mid, "side": side, "knuckle": knuckle, "cone": cone,
            "shift": through / 2 - knuckle, "bend": float(bend), "gap": float(gap), "across": float(across), "through": float(through)}


def problems(d):
    """Plain-English reasons the limb is too small for a hinge, or []."""
    out = []
    if d["mid"] < 2.0 or d["side"] < WALL_MM - 1e-6:
        out.append(f"The limb is only {d['across']:.1f} mm wide along the hinge pin here; a hinge needs about "
                   f"{2.4 + 2 * WALL_MM + 2 * d['clearance']:.0f} mm (three knuckles and the air between them). Pick a fatter spot.")
    if d["cone"] < 0.8 or d["knuckle"] < d["cone"] + d["cone_gap"] + 0.8:
        out.append(f"The limb is only {d['through']:.1f} mm deep here; a hinge needs about 7 mm (a knuckle round the pins "
                   "and a face to stop it). Pick a fatter spot.")
    return out


def _x_slab(lo, hi, big):
    return M.cube((hi - lo, 2 * big, 2 * big)).translate((lo, -big, -big))


def _disc(r, lo, hi):
    """A round knuckle about the x axis, from x = lo to hi."""
    return M.cylinder(hi - lo, r, r, SEG).rotate((0.0, 90.0, 0.0)).translate((lo, 0.0, 0.0))


def _cone(base_r, x0, inward):
    """A 45-degree cone about the x axis, base radius base_r at x = x0, pointing to x0 + inward * base_r."""
    c = M.cylinder(base_r, base_r, 0.0, SEG)                    # along +z, base at 0
    c = c.rotate((0.0, 90.0, 0.0)) if inward > 0 else c.rotate((0.0, -90.0, 0.0))
    return c.translate((x0, 0.0, 0.0))


def build(piece, body, at, axis, clearance, bend=DEFAULT_BEND, bends="back", pin_d=None, gap=0.6, flip=False, out=None):
    """Cut `piece` with a hinge at `at`, the limb running along `axis` from the upper part (kept, two outer knuckles)
    to the lower part (middle knuckle). Returns (upper, lower, facts, notes) or raises ValueError in plain words."""
    at = np.asarray(at, dtype=float)
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    if flip:
        a = -a
    x, y, z = directions(a, bends, out)
    reach = lambda d: float(body.reach(at[None], np.asarray(d, dtype=float)[None])[0])
    px, nx, py, ny = reach(x), reach(-x), reach(y), reach(-y)
    if not all(np.isfinite(v) for v in (px, nx, py, ny)):
        raise ValueError("I couldn't measure the limb here, so I skipped this hinge.")
    centre = at + x * (px - nx) / 2 + y * (py - ny) / 2         # the middle of the limb's slice
    ang = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)          # how far the limb's skin reaches from there, all round
    rays = np.outer(np.cos(ang), x) + np.outer(np.sin(ang), y)
    out = body.reach(np.repeat(centre[None], len(rays), axis=0), rays)
    skin = float(np.max(out[np.isfinite(out)])) if np.isfinite(out).any() else 0.75 * max(px + nx, py + ny)
    d = sizes(px + nx, py + ny, clearance, bend, pin_d, gap)
    bad = problems(d)
    if bad:
        raise ValueError(bad[0])
    pin = centre - y * d["shift"]                               # the knuckle hugs the inside of the bend (-y)
    mat = np.column_stack([x, y, z, pin])
    big = 4.0 * max(d["across"], d["through"]) + 10.0
    g, k, half = d["clearance"], d["knuckle"], d["mid"] / 2
    place = lambda m: m.transform(mat)

    # the cut, only as wide as this limb so a leg or arm next to it isn't cut too. Seen from the side it is bent at the pin:
    # level behind it (the inside of the bend, which opens up anyway as it folds), and rising at 45 degrees in front of it
    # (the stop). A level stop face would print over a thin air gap with nothing under it and sag; the sloped one grows
    # out from the knuckle a layer at a time, and as it goes through the pin it stops the limb squarely.
    reach_cut = skin + 0.8
    gp, long = d["gap"], 4.0 * big
    for _ in range(4):
        tube = M.cylinder(2 * long, reach_cut, reach_cut, SEG + 5).translate((0.0, d["shift"], -long))
        behind = M.cube((2 * big, big, gp)).translate((-big, -big + gp / 2, -gp / 2))
        ahead = M.cube((2 * big, big, gp)).translate((-big, 0.0, -gp / 2)).rotate((-45.0, 0.0, 0.0))
        slab = place(tube ^ (behind + ahead))
        parts = (piece - slab).decompose()
        upper = next((p for p in parts if _holds(p, pin + y * d["shift"] - z * (d["shift"] + gp + 1.0))), None)
        lower = next((p for p in parts if _holds(p, pin + y * d["shift"] + z * (gp + 1.0))), None)
        if upper is not None and lower is not None and upper is not lower:
            break
        reach_cut *= 1.4
    else:
        raise ValueError("A cut here doesn't split the limb into two pieces. Pick a narrower spot, like the middle of a leg or arm.")
    extra = [p for p in parts if p is not upper and p is not lower]

    middle = place(_x_slab(-half, half, big))
    outside = place(_x_slab(half, big, big) + _x_slab(-big, -half, big))
    outer = place(_x_slab(half + g, big, big) + _x_slab(-big, -half - g, big))
    w = d["across"] / 2 + 0.8                                    # the knuckles reach no further sideways than this limb
    ring = lambda r: place(_disc(r, -w, w))
    x0 = half + g                                                # where the outer knuckles' inner faces are
    root = lambda lo, hi: _disc(d["cone"], lo, hi)                 # each pin is rooted 0.5 mm into its knuckle, so it is truly joined
    pins = place(_cone(d["cone"], x0, -1) + _cone(d["cone"], -x0, 1) + root(x0 - 0.01, x0 + 0.5) + root(-x0 - 0.5, -x0 + 0.01))
    hollows = place(_cone(d["cone"] + d["cone_gap"], x0, -1) + _cone(d["cone"] + d["cone_gap"], -x0, 1))

    lower = (lower - (outside ^ ring(k + g))) + (piece ^ middle ^ ring(k))
    lower = lower - hollows
    upper = (upper - (place(_x_slab(-half - g, half + g, big)) ^ ring(k + g))) + (piece ^ outer ^ ring(k)) + pins

    # the lower part folds towards -y up to the bend asked for: the upper part makes way wherever it would swing into it.
    # Done in the side view (2D), one band of the pin's length at a time: fast and sure (a 3D union of many turned copies
    # can stall), and it can only take away a little more than needed, never less.
    rows = np.array([y, z, x])                                    # side view: X = y, Y = z, and the pin's length is the depth
    to_side = np.column_stack([rows, -rows @ pin])
    back = np.column_stack([y, z, x, pin])
    reach_r = (1.15 if d["bend"] <= 100 else 1.6) * max(d["across"], d["through"]) + 2.0
    near = (lower ^ M.sphere(reach_r, 32).translate(tuple(float(v) for v in pin))).transform(to_side)
    most = d["bend"] + 2.0
    angles = np.linspace(0.0, most, max(2, int(math.ceil(most / 3.0)) + 1))
    sweep = None
    for lo_x, hi_x in ((-half - g, half + g), (half, w), (-w, -half)):
        band = near ^ M.cube((4 * reach_r, 4 * reach_r, hi_x - lo_x)).translate((-2 * reach_r, -2 * reach_r, lo_x))
        if band.is_empty():
            continue
        shadow = band.project()
        swept = manifold3d.CrossSection.batch_boolean([shadow.rotate(float(t)) for t in angles], manifold3d.OpType.Add)
        swept = swept - manifold3d.CrossSection.circle(k + g, SEG)   # (round the pin it only turns in place: keep the pins)
        solid = swept.extrude(hi_x - lo_x).translate((0.0, 0.0, lo_x)).transform(back)
        sweep = solid if sweep is None else sweep + solid
    notes = []
    before = upper.volume()
    if sweep is not None and (upper ^ sweep).volume() > 0.01:
        upper = upper - sweep
    lost = before - upper.volume()
    bits = sorted(upper.decompose(), key=lambda b: -b.volume())
    upper, loose = bits[0], [b for b in bits[1:] if b.volume() >= 2.0]
    if loose:
        notes.append("Warning: making room for the bend cut a piece of the upper part loose. Try a smaller bend.")
    bits = sorted(lower.decompose(), key=lambda b: -b.volume())
    lower = bits[0]
    if not _holds(upper, pin + x * (x0 + 0.4) + z * (0.5 * k)):
        raise ValueError("The hinge's outer knuckles came loose here. Try a smaller bend or a fatter spot.")
    facts = dict(d, pin=pin, x=x, y=y, z=z, extra=extra + loose, lost=lost,
                 lower_point=pin + z * -((k + d["cone"] + d["cone_gap"]) / 2),
                 upper_point=pin + x * (x0 + 0.5) + z * (0.5 * k))
    return upper, lower, facts, notes


def _about(m, axis, degrees, centre):
    """Turn a solid about a line through `centre` along `axis`."""
    t = math.radians(degrees)
    k = np.asarray(axis, dtype=float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    c = np.asarray(centre, dtype=float)
    return m.transform(np.column_stack([R, c - R @ c]))


def _holds(piece, point):
    probe = M.sphere(0.12, 12).translate(tuple(float(v) for v in point))
    return (piece ^ probe).volume() > 1e-7


def sample(clearance, across=10.0, through=10.0, bend=DEFAULT_BEND, pin_d=None, gap=0.6):
    """A small test print: an upright bar with one hinge in it, to try the fit before the whole toy."""
    from . import repair
    from .joints import Body
    h = 2 * max(across, through) + 16.0
    bar = M.cube((across, through, h)).translate((-across / 2, -through / 2, 0.0))
    v, f = repair.from_manifold(bar)
    upper, lower, facts, _ = build(bar, Body(v, f), np.array([0.0, 0.0, h / 2]), np.array([0.0, 0.0, -1.0]),
                                   clearance, bend, "back", pin_d, gap)
    return upper, lower, facts
