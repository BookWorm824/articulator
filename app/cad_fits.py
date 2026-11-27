"""Things that fit together and move on the shape board (CAD studio A6).

  snap hook   a springy hook with a catch at its tip: it bends as it goes in, then clicks into a window (a box hole)
  lip         a cutting line can add a lip and groove: a ridge round the bottom half's cut edge that slots into a groove
              in the top half, so a two-part shell lines up and stays put
  moves       a shape (and every shape with the same moves) can be marked as the moving part of a joint: turning round an
              axis (a hinge, a turning joint) or sliding along one (a slider). The 'wiggle it' check then turns or slides that
              part, step by step, to find how far it really goes before it hits something, and checks the moving part
              doesn't touch the rest where it was printed (it would be stuck)

The gaps come from your printer's calibration and never grow with the part.
"""
from __future__ import annotations

import json
import math

import numpy as np

MOVE_KINDS = ("turn", "slide")


def snap_sizes(s):
    """(width, beam thickness, length, how far the catch sticks out, how tall the catch is) of a snap hook."""
    w, t, L = (float(v) for v in s["size"])
    c = round(max(0.8, min(2.5, t * 0.75)), 2)
    return w, t, L, c, round(3 * c, 2)


def snap_part(s):
    """A snap hook standing up from its base: a springy beam (its back at y = -thickness, its front at y = 0) with a catch
    near the top sticking out to the front. The catch's underside slopes at 45 degrees, so it prints with no support and
    holds firmly but can be pulled apart; its top slopes back more steeply so it slides in easily."""
    from build123d import Plane, Polygon, extrude
    w, t, L, c, bh = snap_sizes(s)
    if bh + 1 > L:
        raise ValueError("the hook is too short for its catch: make it longer or thinner")
    prof = [(-t, 0.0), (0.0, 0.0), (0.0, L - bh), (c, L - bh + c), (c, L - bh + c + 0.4), (0.0, L), (-t, L)]
    return extrude(Plane.YZ * Polygon(*prof, align=None), amount=w / 2, both=True)


def describe_snap(s):
    w, t, L, c, _ = snap_sizes(s)
    return f"Snap hook, {w:g} mm wide, {t:g} mm thick, {L:g} mm long (catch {c:g} mm)"


# ----------------------------------------------------------------------------
# Lip and groove on a cutting line
# ----------------------------------------------------------------------------

def lip_and_groove(bottom, top, height, gap, notes=None):
    """A lip round the inside of the bottom half's cut edge, and the matching groove in the top half (before the top is
    turned over). Walls are measured from the cut; too thin (under 1.6 mm) and it's left plain, with a note."""
    import manifold3d
    sec = bottom.slice(height - 0.05)                         # just under the cut face (the face itself slices to nothing)
    if sec.is_empty():
        return bottom, top
    rings = sec.to_polygons()
    area = sec.area()
    perim = sum(float(np.sum(np.linalg.norm(np.diff(np.vstack([r, r[:1]]), axis=0), axis=1))) for r in rings)
    wall = 2 * area / max(perim, 1e-6)
    if wall < 1.6:
        if notes is not None:
            notes.append(f"The walls at the cutting line are {wall:.1f} mm, too thin for a lip (it needs 1.6 mm), so the cut is left plain.")
        return bottom, top
    outer = manifold3d.CrossSection([r for r in rings if _ring_area(r) > 0], manifold3d.FillRule.Positive)
    inner_half = sec ^ outer.offset(-wall / 2, manifold3d.JoinType.Miter)
    if inner_half.is_empty() or inner_half.area() < 1.0:
        return bottom, top
    lip_h = round(min(4.0, max(2.0, 1.5 * wall)), 1)
    while True:                       # the groove needs top to hold it, with 0.8 mm left above, or the top would split or get windows
        probe = inner_half.extrude(lip_h + 0.3 + 0.8).translate((0.0, 0.0, height - 0.01))
        if (probe - top).volume() < 0.02 * probe.volume():
            break
        lip_h = round(lip_h - 0.5, 1)
        if lip_h < 1.5:
            if notes is not None:
                notes.append("The top half is too thin above the cutting line for a lip and groove, so the cut is left plain. "
                             "Move the cutting line lower to get one.")
            return bottom, top
    lip = inner_half.offset(-gap, manifold3d.JoinType.Miter).extrude(lip_h + 0.01).translate((0.0, 0.0, height - 0.01))
    groove = inner_half.extrude(lip_h + 0.3).translate((0.0, 0.0, height - 0.01))
    if notes is not None:
        notes.append(f"A {lip_h:g} mm lip round the bottom half's edge slots into a groove in the top (with your {gap:g} mm gap), so they line up.")
    return bottom + lip, top - groove


def _ring_area(r):
    r = np.asarray(r)
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# ----------------------------------------------------------------------------
# Joints: what moves, and the wiggle test
# ----------------------------------------------------------------------------

def clean_moves(m):
    """A 'moves' setting tidied up, or None if it can't be read."""
    if not isinstance(m, dict) or str(m.get("kind", "")).lower() not in MOVE_KINDS:
        return None
    try:
        axis = [round(float(v), 2) for v in m.get("axis", [0, 0, 1])][:3]
        at = [round(float(v), 2) for v in m.get("at", [0, 0, 0])][:3]
        lo, hi = round(float(m.get("lo", -180)), 2), round(float(m.get("hi", 180)), 2)
    except (TypeError, ValueError):
        return None
    if len(axis) != 3 or len(at) != 3 or sum(abs(v) for v in axis) < 1e-6:
        return None
    big = 360 if str(m["kind"]).lower() == "turn" else 400
    return {"kind": str(m["kind"]).lower(), "axis": axis, "at": at, "lo": max(-big, min(lo, 0.0)), "hi": min(big, max(hi, 0.0))}


def moved(solid, moves, amount):
    """The solid turned (degrees) or slid (mm) by the amount, round/along the joint's axis."""
    a = np.asarray(moves["axis"], dtype=float)
    a = a / np.linalg.norm(a)
    if moves["kind"] == "slide":
        return solid.translate(tuple(float(v) for v in a * amount))
    p = np.asarray(moves["at"], dtype=float)
    th = math.radians(amount)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * (k @ k)                 # turning round the axis (Rodrigues)
    t = p - R @ p
    m = np.hstack([R, t[:, None]])
    return solid.transform(m)


def wiggle(fixed, moving, moves, gap):
    """Turn or slide the moving part step by step each way until it hits the rest. Returns {stuck, lo, hi, text}."""
    import manifold3d
    rest = fixed if not isinstance(fixed, list) else (manifold3d.Manifold.batch_boolean(fixed, manifold3d.OpType.Add) if len(fixed) > 1 else fixed[0])
    touching = (moving ^ rest).volume()
    near = moving.min_gap(rest, max(1.0, 3 * gap))
    stuck = touching > 1e-3 or near < gap * 0.8 - 0.01          # (a little under the gap, for curves made of flat facets)
    turn = moves["kind"] == "turn"
    step = 5.0 if turn else 0.5
    tol = 0.05 * max(1.0, min(moving.volume(), rest.volume())) ** (1 / 3)        # a scrape smaller than this is ignored

    def free_to(limit, sign):
        reached = 0.0
        n = int(abs(limit) // step)
        for k in range(1, n + 1):
            amt = sign * k * step
            if (moved(moving, moves, amt) ^ rest).volume() > tol:
                return reached, True
            reached = amt
        return reached, False

    hi, hit_hi = free_to(moves["hi"], 1) if moves["hi"] > 0 else (0.0, False)
    lo, hit_lo = free_to(moves["lo"], -1) if moves["lo"] < 0 else (0.0, False)
    unit = "°" if turn else " mm"
    if not stuck and lo == 0 and hi == 0 and (hit_hi or hit_lo):
        stuck = True                                  # it prints free but can't move either way: blocked
        text = (f"It can't {'turn' if turn else 'slide'} at all: it hits the rest as soon as it moves. "
                "Give it more room where it would move, or move whatever is in the way.")
    elif stuck:
        text = (f"The moving part touches the rest where it is printed (closest gap {near:.2f} mm), so it would print stuck. "
                f"Leave at least your {gap:g} mm gap all round it.")
    else:
        how = "turns" if turn else "slides"
        text = (f"It {how} freely from {lo:g}{unit} to {hi:g}{unit}"
                + (" (then it stops against the rest)" if hit_hi or hit_lo else "") + f", with at least {near:.2f} mm of gap where it is printed.")
    return {"stuck": bool(stuck), "lo": lo, "hi": hi, "text": text, "gap": round(float(near), 2)}


def moves_key(m):
    return json.dumps(m, sort_keys=True)
