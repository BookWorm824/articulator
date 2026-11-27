"""The dollhouse furniture's look: soft and deep, not boxy (research/furniture-styles.md, 21 November 2026).

The best miniature furniture isn't more detailed than ours was; it is softer and has more depth:

  rounded edges (crisp about 1 mm, soft 2 mm, chunky 4 mm at 7.5 cm figures), with the corners you see from the front
  standing upright in the print, and the edges that lie on the bed kept square;
  the case lifted: a plinth set well back, side panels with an arch, or little legs (round, tapered or turned) that print
  standing up on their own and push into holes underneath;
  fronts set inside the frame, with a sunk panel, a raised panel with a 45 degree bevel, an arched panel or beadboard;
  pulls with presence: mushroom knobs (two on wide drawers), pill bars and cup pulls, in the metal colour;
  soft bedding (rounded mattress, quilting, a turned-down sheet, a pill pillow) and shaped headboards.

Everything is shaped so it still prints with no supports in the way each part already prints (cases on their backs, drawers
standing on their floors, doors flat): no ledge sticks out more than half a millimetre past the layer under it.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

M = manifold3d.Manifold
CS = manifold3d.CrossSection
MITER = manifold3d.JoinType.Miter
ROUND = manifold3d.JoinType.Round

EDGES = {"crisp": 1.0, "soft": 2.0, "chunky": 4.0}          # edge radius at 7.5 cm figures
PEG_LEG_D, LEG_HOLE_EXTRA, LEG_PEG_LEN = 2.0, 0.24, 2.2


def rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def union3(solids):
    solids = [s for s in solids if s is not None and not s.is_empty()]
    return M.batch_boolean(solids, manifold3d.OpType.Add) if solids else M()


def rounded(x0, y0, x1, y1, r):
    r = max(0.0, min(r, (x1 - x0) / 2 - 0.01, (y1 - y0) / 2 - 0.01))
    if r < 0.05:
        return rect(x0, y0, x1, y1)
    return rect(x0 + r, y0 + r, x1 - r, y1 - r).offset(r, ROUND, circular_segments=48)


def max_radius(wall):
    """The biggest corner radius that still leaves about 1 mm of wall where an opening's corner is nearest."""
    return max(0.5, (wall * math.sqrt(2) - 1.0) / (math.sqrt(2) - 1))


# ----------------------------------------------------------------------------
# A face's decoration, in the face's own terms: (u, v) across it, w out of it (0 = the face)
# ----------------------------------------------------------------------------
def panel_decor(x0, y0, x1, y1, style, k):
    """Sunk, raised or arched panel, or beadboard, on a front x0..x1 by y0..y1. Returns (add, cut) in face terms."""
    fw = max(1.5, 2.0 * k)
    w, h = x1 - x0, y1 - y0
    if style in ("inset_plain", "plain") or min(w, h) < 2 * fw + 3:
        return M(), M()
    inner = rect(x0 + fw, y0 + fw, x1 - fw, y1 - fw)
    if style == "recessed":
        return M(), inner.extrude(0.46).translate((0, 0, -0.45))
    if style == "arched":
        r = (w - 2 * fw) / 2
        top = y1 - fw
        shape = rect(x0 + fw, y0 + fw, x1 - fw, max(y0 + fw + 0.5, top - r)) + CS.circle(r, 48).translate(((x0 + x1) / 2, top - r))
        shape = shape ^ inner
        return M(), shape.extrude(0.46).translate((0, 0, -0.45))
    if style == "raised":
        b = 1.0 * k
        if min(w, h) < 2 * (fw + b) + 2:
            return M(), M()
        base = inner.extrude(0.06).translate((0, 0, -0.05))          # a hair into the face, so it joins it
        top = rect(x0 + fw + b, y0 + fw + b, x1 - fw - b, y1 - fw - b).extrude(0.01).translate((0, 0, 0.4))
        return M.batch_hull([base, top]), M()
    if style == "beadboard":
        step = max(1.8, 2.2 * k)
        grooves, u = [], x0 + step
        while u < x1 - step * 0.6:
            grooves.append(rect(u - 0.25, y0 + fw * 0.6, u + 0.25, y1 - fw * 0.6))
            u += step
        if not grooves:
            return M(), M()
        return M(), CS.batch_boolean(grooves, manifold3d.OpType.Add).extrude(0.41).translate((0, 0, -0.4))
    return M(), M()


def pull_parts(x0, y0, x1, y1, pull, k, depth_through, horizontal=True):
    """The pull for a front x0..x1 by y0..y1 (in face terms): (add, cut, knob spots). Knob spots are where printed knobs
    push in. Pills and cups lean their undersides at 45 degrees, so they print on a front that stands up."""
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2 if h < 14 * k else y1 - min(6 * k, h * 0.3)
    if pull in ("knob", "filament"):
        spots = [(cx, cy)] if w <= 45 * k else [(x0 + w * 0.27, cy), (x1 - w * 0.27, cy)]
        d = 1.9 if pull == "filament" else 1.8
        holes = union3([M.cylinder(depth_through + 2, d / 2, d / 2, 24).translate((sx, sy, -depth_through - 1)) for sx, sy in spots])
        return M(), holes, spots
    if pull == "groove":
        r = min(2.4 * k, h * 0.33, w * 0.2)
        return M(), M.cylinder(4, r, r, 48).translate((cx, y1, -2)), []
    if pull == "pill":
        if horizontal:
            pl, ph = min(0.4 * w, 16 * k), max(2.0, 2.2 * k)
            shape = rect(cx - pl / 2 + ph / 2, cy - ph / 2, cx + pl / 2 - ph / 2, cy + ph / 2) + \
                CS.circle(ph / 2, 24).translate((cx - pl / 2 + ph / 2, cy)) + CS.circle(ph / 2, 24).translate((cx + pl / 2 - ph / 2, cy))
        else:
            pl, ph = min(0.5 * h, 18 * k), max(2.0, 2.2 * k)
            shape = rect(cx - ph / 2, cy - pl / 2 + ph / 2, cx + ph / 2, cy + pl / 2 - ph / 2) + \
                CS.circle(ph / 2, 24).translate((cx, cy - pl / 2 + ph / 2)) + CS.circle(ph / 2, 24).translate((cx, cy + pl / 2 - ph / 2))
        return _lean(shape, max(1.4, 1.6 * k)), M(), []
    if pull == "cup":
        r = min(0.16 * w, 5.0 * k, h * 0.35)
        if r < 1.5:
            return M(), M.cylinder(4, min(2.4 * k, h * 0.33, w * 0.2), min(2.4 * k, h * 0.33, w * 0.2), 48).translate((cx, y1, -2)), []
        half = (CS.circle(r, 48).translate((cx, cy)) ^ rect(cx - r - 1, cy - r - 1, cx + r + 1, cy)).translate((0, r * 0.4))
        hollow = (CS.circle(r * 0.62, 48).translate((cx, cy)) ^ rect(cx - r, cy - r, cx + r, cy)).translate((0, r * 0.4))
        cut = hollow.extrude(3).translate((0, 0, 0.6)) if not hollow.is_empty() else M()
        return _lean(half, max(1.3, 1.5 * k)), cut, []
    return M(), M(), []


def _lean(shape, depth):
    """A raised shape whose underside leans back at 45 degrees (it gets shorter upward as it stands out)."""
    if shape.is_empty() or shape.area() < 0.5:
        return M()
    b = shape.bounds()
    depth = min(depth, (b[3] - b[1]) * 0.6)
    if depth < 0.4:
        return M()
    base = shape.extrude(0.51).translate((0, 0, -0.5))              # rooted into the face (down to a sunk panel's floor)
    upper = shape ^ rect(b[0] - 1, b[1] + depth, b[2] + 1, b[3] + 1)
    if upper.is_empty() or not _convex(shape):
        return shape.extrude(min(depth, 0.45) + 0.5).translate((0, 0, -0.5))
    return M.batch_hull([base, upper.extrude(0.01).translate((0, 0, depth))])


def _convex(cs):
    polys = cs.to_polygons()
    return len(polys) == 1


def knob(kit, through):
    """A mushroom knob: a broad flat face with a deep 45 degree bevel round it, so it prints face down; peg up."""
    k = kit.k
    d = max(2.8, 3.0 * k)
    head = max(1.6, 1.8 * k)
    bevel = head * 0.55
    face = M.cylinder(bevel, d / 2 - bevel, d / 2, 48) + M.cylinder(head - bevel, d / 2, d / 2 * 0.8, 48).translate((0, 0, bevel - 0.01))
    peg = M.cylinder(through - 0.3, 0.8, 0.8, 24).translate((0, 0, head - 0.02))
    return face + peg, head


# ----------------------------------------------------------------------------
# Legs that print on their own and push in underneath
# ----------------------------------------------------------------------------
def leg(kind, height, k):
    """A leg standing on its foot, the peg on top. kind: legs_round, legs_tapered, legs_turned."""
    if kind == "legs_turned":
        h = height
        prof = [(0, 0), (1.5 * k, 0), (1.7 * k, 0.08 * h), (1.25 * k, 0.22 * h), (1.25 * k, 0.32 * h), (2.0 * k, 0.55 * h),
                (1.35 * k, 0.75 * h), (1.9 * k, 0.86 * h), (1.9 * k, h), (0, h)]
        body = CS([[(max(0.0, r), z) for r, z in prof]], manifold3d.FillRule.NonZero).revolve(48)
    elif kind == "legs_tapered":
        body = M.cylinder(height, 1.2 * k, 2.2 * k, 48)
    else:
        body = M.cylinder(height, 1.85 * k, 2.1 * k, 48)
    peg = M.cylinder(LEG_PEG_LEN, PEG_LEG_D / 2, PEG_LEG_D / 2, 24).translate((0, 0, height - 0.01))
    return body + peg


def leg_spots(W, D, k, inset=None):
    i = inset if inset is not None else max(2.4, 2.8 * k)
    return [(i, i), (W - i, i), (i, D - i), (W - i, D - i)]


# ----------------------------------------------------------------------------
# Beds
# ----------------------------------------------------------------------------
def headboard_profile(kind, ov, D, h, k):
    """A headboard (or footboard) outline in (y, z): y from the front (-ov) to the back (D, on the printer's bed when the bed
    prints on its back). Any shape is drawn, then its tops are eased so nothing rises faster than 45 degrees going away
    from the bed (the frontward direction in the print), which keeps it printable with no supports."""
    ys = np.linspace(-ov, D, 160)
    span = D + ov
    c = (D - ov) / 2
    if kind == "arch":
        hz = h - 0.35 * span + np.sqrt(np.maximum(0.0, (0.35 * span) ** 2 * (1 - ((ys - c) / (span / 2)) ** 2)))
    elif kind == "scallop":
        n = 3
        w = span / n
        hz = np.array([h - 0.25 * w + 0.25 * w * math.sqrt(max(0.0, 1 - (((y + ov) % w) - w / 2) ** 2 / (w / 2) ** 2)) for y in ys])
    elif kind == "posts_with_finials":
        post = 3.0 * k
        body = h * 0.82
        hz = np.full_like(ys, body)
        for py in (-ov + post / 2, D - post / 2):
            near = np.abs(ys - py) <= post / 2
            hz[near] = h
            fin = np.abs(ys - py) <= post * 0.75
            hz[fin] = np.maximum(hz[fin], h + 2.2 * k - np.abs(ys[fin] - py) * 1.2)
    else:
        r = min(6 * k, h * 0.4)
        hz = np.full_like(ys, h)
        front = ys < -ov + r
        hz[front] = h - r + np.sqrt(np.maximum(0.0, r ** 2 - (ys[front] - (-ov + r)) ** 2))
    # ease: walking from the back (on the bed) to the front, the top may rise at most 45 degrees
    for i in range(len(ys) - 2, -1, -1):
        hz[i] = min(hz[i], hz[i + 1] + (ys[i + 1] - ys[i]) * 0.95)
    pts = [(D, 0.0), (-ov, 0.0)] + [(float(y), float(z)) for y, z in zip(ys, hz)]
    return CS([pts], manifold3d.FillRule.NonZero)


def mattress(x0, x1, y0, y1, z0, h, style, k):
    """A soft mattress: rounded along its top front and its two ends (the back lies on the bed), quilted or tufted."""
    r = min(2.4 * k, h * 0.55)
    along = rounded_corner_profile(y0, y1, z0, z0 + h, r, front_only=True)     # (y, z), extruded along x
    ends = rounded(x0, z0 - r - 1, x1, z0 + h, r)                              # (x, z), extruded along y
    a = _along_x(along, x0, x1)
    b = _along_y(ends, y0 - 1, y1 + 1)
    m = a ^ b
    if style == "quilted_with_sheet":
        step = max(5.0, 7.0 * k)
        lines = []
        x = x0 + 26 * k
        while x < x1 - step * 0.5:
            lines.append(M.cube((0.5, y1 - y0 - 2 * r, 1.0)).translate((x, y0 + r, z0 + h - 0.4)))
            x += step
        y = y0 + r + step * 0.6
        while y < y1 - step * 0.3:
            lines.append(M.cube((x1 - x0 - 26 * k - 2, 0.5, 1.0)).translate((x0 + 26 * k, y, z0 + h - 0.4)))
            y += step
        if lines:
            m = m - union3(lines)
        sheet = M.cube((8 * k, y1 - y0 - 0.2, 0.5)).translate((x0 + 17 * k, y0 + 0.1, z0 + h - 0.01))
        m = m + sheet
    elif style == "tufted":
        step = max(6.0, 8.0 * k)
        dents = []
        x = x0 + 26 * k
        while x < x1 - step * 0.4:
            y = y0 + r + step * 0.5
            while y < y1 - step * 0.3:
                dents.append(M.sphere(0.9, 16).translate((x, y, z0 + h + 0.3)))
                y += step
            x += step
        if dents:
            m = m - union3(dents)
    return m


def pillow(x0, x1, y0, y1, z0, h, k):
    """A pill-shaped pillow: soft round ends and a soft front; its back runs to the bed's back edge (it prints there)."""
    along = rounded_corner_profile(y0, y1, z0, z0 + h, h * 0.55, front_only=True)
    ends = rounded(x0, z0 - h, x1, z0 + h, h * 0.9)
    return _along_x(along, x0, x1) ^ _along_y(ends, y0 - 1, y1 + 1)


def rounded_corner_profile(y0, y1, z0, z1, r, front_only=True):
    """(y, z): a rectangle with its top front corner (low y, high z) rounded."""
    r = max(0.05, min(r, (y1 - y0) / 2, (z1 - z0) - 0.05))
    return rect(y0, z0, y1, z1 - r) + rect(y0 + r, z0, y1, z1) + CS.circle(r, 32).translate((y0 + r, z1 - r))


def _along_x(cs, x0, x1):
    solid = cs.extrude(x1 - x0)                          # (y, z, x)
    return solid.transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))


def _along_y(cs, y0, y1):
    solid = cs.extrude(y1 - y0)                          # (x, z, y)
    return solid.transform(np.array([[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0]], dtype=float))
