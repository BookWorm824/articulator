"""The dollhouse's outside details, so it doesn't look flat and cheap (research/dollhouse-styles.md, 21 November 2026).

The best houses put things at three or four depths, so light makes shadows at every step. Everything here is raised relief on
a wall panel's outside face, which prints facing up, so nothing needs supports:

  siding raised, not cut: clapboard rows that step out at each board's foot, board-and-batten strips, raised bricks or
  stones (mortar 0.8 mm), or plain render with timber framing laid on it;
  corner boards up each free edge and a plinth along the ground floor;
  window sets: a deep frame, a sill and a lintel (or a pediment, or a keystone over an arch), shutters each side,
  and a window box with plants and flowers;
  a canopy over the front door.

Colours each come back more than once (the research's rule): trim on frames, sills and corner boards; the accent on shutters,
window boxes and timber; the roof colour on the canopy and the plants; the floor colour on the plinth.
Relief stays clear of the grooves at the top and bottom of a panel (3 mm short of edges that meet another part).
Sizes are for 7.5 cm figures and grow with the rooms; how far things stand out stays about the same.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

M = manifold3d.Manifold
CS = manifold3d.CrossSection
MITER = manifold3d.JoinType.Miter
ROUND = manifold3d.JoinType.Round


def rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def union2(shapes):
    shapes = [s for s in shapes if s is not None and not s.is_empty()]
    return CS.batch_boolean(shapes, manifold3d.OpType.Add) if shapes else CS()


def union3(solids):
    solids = [s for s in solids if s is not None and not s.is_empty()]
    return M.batch_boolean(solids, manifold3d.OpType.Add) if solids else M()


def raise_(cs, up, T, soft=0.0):
    """A flat shape standing `up` mm out of the outside face (z = T)."""
    if cs.is_empty() or up <= 0:
        return M()
    solid = cs.extrude(up + 0.01).translate((0, 0, T - 0.01))
    if soft > 0:
        from . import makers
        solid = makers.round_top_auto(solid, soft)
    return solid


def along_u(profile, u0, u1):
    """A shape drawn in (v, out of the face), run along the wall from u0 to u1."""
    solid = profile.extrude(u1 - u0)                     # (v, w, u)
    return solid.transform(np.array([[0, 0, 1, u0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))


class Sizes:
    """Detail sizes for a house: widths and heights grow with the rooms; how far things stand out barely does."""

    def __init__(self, z):
        k = z.clear / 130.0
        u = max(1.0, min(1.25, k))                       # standing-out heights: a little more at 1:12
        self.k = k
        self.frame_w, self.frame_up = 4.5 * k, 1.8 * u
        self.sill_h, self.sill_up, self.sill_ext = 2.6 * k, 3.0 * u, 2.6 * k
        self.lintel_h, self.lintel_up = 3.2 * k, 2.8 * u
        self.board_w, self.board_up = 8.5 * k, 1.6 * u
        self.plinth_h, self.plinth_up = 12.0 * k, 1.8 * u
        self.margin = 3.0
        self.row, self.step = 7.0 * k, 0.9 * u
        self.batten_w, self.batten_gap, self.batten_up = 2.0 * k, 9.0 * k, 1.2 * u
        self.brick_up, self.stone_up, self.mortar = 0.8 * u, 1.0 * u, 0.8
        self.beam_w, self.beam_up = 3.0 * k, 1.3 * u
        self.shutter_up = 1.4 * u
        self.box_h, self.box_up, self.leaf_up = 7.5 * k, 4.2 * u, 5.6 * u
        self.canopy_up = 4.5 * u


def window_rect(cut):
    b = cut.bounds()
    return b[0], b[1], b[2], b[3]


def decorate(z, p, look, cuts, ground):
    """The outside details for one wall panel, in its own terms (x along it, y up, z through it; the outside face at z = T).
    cuts: [(kind, cut shape, shape name)] for its openings. ground: it stands on the ground floor.
    Returns [(role, solid)]: roles are "trim", "accent", "roof", "floor", "walls"."""
    from .dollhouse import GD, T
    d = Sizes(z)
    L, H = p["L"], p["H"]
    out = []
    lo, hi = GD + 0.3, H - GD - 0.3                      # clear of the grooves top and bottom
    free_ends = p["kind"] == "side"                      # a side wall's ends are free; a back wall's ends meet the side walls
    edge = 0.4 if free_ends else 0.3
    face = rect(edge, lo, L - edge, hi)
    keep = []                                            # where the siding must not go
    # --- corner boards up both ends
    if look.get("corner_boards", True):
        boards = union2([rect(edge, lo, edge + d.board_w, hi), rect(L - edge - d.board_w, lo, L - edge, hi)])
        out.append(("trim", raise_(boards, d.board_up, T, soft=0.4)))
        keep.append(boards)
    # --- a plinth along the bottom of the ground floor
    plinth_kind = look.get("plinth", "plain")
    if ground and plinth_kind != "none":
        band = rect(edge, GD + 0.05, L - edge, GD + 0.05 + d.plinth_h)
        door_zone = union2([c.offset(d.frame_w + 0.8, MITER) for kind, c, _ in cuts if kind in ("door", "door_open", "doorway")])
        band = band - door_zone
        if plinth_kind == "stone":
            band = band - _joints("stone", L, GD + 0.05, GD + 0.05 + d.plinth_h, d, seed=int(L))
        out.append(("floor", raise_(band, d.plinth_up, T, soft=0.3)))
        keep.append(rect(edge, GD, L - edge, GD + 0.05 + d.plinth_h))
    # --- openings: frames, sills, lintels, shutters, window boxes; the door's canopy
    for kind, cut, shape in cuts:
        x0, y0, x1, y1 = window_rect(cut)
        cu = (x0 + x1) / 2
        if kind == "window":
            parts, zone = _window(cut, shape, look, d, T, L, lo, hi)
        else:
            parts, zone = _door_trim(cut, look, d, T, lo, hi)
        out += parts
        keep.append(zone)
    keep_all = union2(keep).offset(0.4, MITER) if keep else CS()
    # --- the siding itself, raised
    siding = look.get("siding", "clapboard")
    region = face - keep_all
    if not region.is_empty():
        out += _siding(siding, region, L, lo, hi, d, T, seed=int(L * 7) + len(cuts))
    return [(role, s) for role, s in out if s is not None and not s.is_empty()]


def _joints(kind, L, lo, hi, d, seed=7):
    """Mortar lines for brick or stone, between lo and hi."""
    lines = []
    row = {"brick": max(5.0, 5.5 * d.k), "stone": max(8.0, 9.0 * d.k)}[kind]
    long = row * (2.1 if kind == "brick" else 1.7)
    rnd = random.Random(seed)
    v, n = lo, 0
    w = d.mortar
    while v < hi - 0.5:
        top = min(v + row, hi)
        lines.append(rect(-1, top - w / 2, L + 1, top + w / 2))
        u = (long / 2) * (n % 2) + (rnd.uniform(0, long * 0.4) if kind == "stone" else 0.0)
        while u < L:
            lines.append(rect(u - w / 2, v, u + w / 2, top))
            u += long * (rnd.uniform(0.7, 1.3) if kind == "stone" else 1.0)
        v, n = top, n + 1
    return union2(lines)


def _siding(kind, region, L, lo, hi, d, T, seed=7):
    if kind == "clapboard":
        rows = []
        v = lo
        while v < hi - 1.0:
            top = min(v + d.row, hi)
            strip = region ^ rect(-1, v, L + 1, top)
            if not strip.is_empty():
                wedge = along_u(CS([[(v, -0.01), (top, -0.01), (top, 0.15), (v, d.step)]]), -1, L + 1)
                rows.append(strip.extrude(d.step + 0.02).translate((0, 0, -0.01)) ^ wedge)
            v = top
        return [("walls", union3(rows).translate((0, 0, T)))]
    if kind == "board_and_batten":
        bars, u = [], d.batten_gap
        while u < L - 1:
            bars.append(rect(u - d.batten_w / 2, lo, u + d.batten_w / 2, hi))
            u += d.batten_gap
        return [("walls", raise_(region ^ union2(bars), d.batten_up, T, soft=0.3))]
    if kind in ("brick", "stone"):
        blocks = region - _joints(kind, L, lo, hi, d, seed)
        return [("walls", raise_(blocks, d.brick_up if kind == "brick" else d.stone_up, T))]
    if kind == "half_timber":
        b = region.bounds()
        w = d.beam_w
        mid = lo + (hi - lo) * 0.45
        beams = [rect(b[0], lo, b[2], lo + w), rect(b[0], hi - w, b[2], hi), rect(b[0], mid - w / 2, b[2], mid + w / 2)]
        step = max(24.0 * d.k, (b[2] - b[0]) / 5)
        u = b[0] + step
        n = 0
        while u < b[2] - 2:
            beams.append(rect(u - w / 2, lo, u + w / 2, hi))
            # a brace in the lower half, leaning one way then the other
            a, c = (u - step + w, u - w) if n % 2 == 0 else (u - w, u - step + w)
            beams.append(_bar((a, lo + w), (c, mid - w / 2), w))
            u += step
            n += 1
        return [("accent", raise_(region ^ union2(beams), d.beam_up, T, soft=0.3))]
    return []                                             # smooth render: the wall itself


def _bar(p0, p1, w):
    """A straight bar `w` wide from p0 to p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy) or 1.0
    ox, oy = -dy / n * w / 2, dx / n * w / 2
    pts = [(p0[0] + ox, p0[1] + oy), (p0[0] - ox, p0[1] - oy), (p1[0] - ox, p1[1] - oy), (p1[0] + ox, p1[1] + oy)]
    area = sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))
    return CS([pts if area > 0 else pts[::-1]])


def _window(cut, shape, look, d, T, L, lo, hi):
    """A window set: frame, sill, a head (lintel, pediment or keystone), shutters, a window box. Returns (parts, zone)."""
    x0, y0, x1, y1 = window_rect(cut)
    w, cu = x1 - x0, (x0 + x1) / 2
    parts, zone = [], []
    frame = cut.offset(d.frame_w, ROUND if shape == "round" else MITER) - cut
    parts.append(("trim", raise_(frame, d.frame_up, T, soft=0.4)))
    zone.append(cut.offset(d.frame_w, MITER))
    fx0, fx1 = x0 - d.frame_w, x1 + d.frame_w
    # sill: under the frame, reaching past it each side
    sill = rect(fx0 - d.sill_ext, y0 - d.frame_w - d.sill_h, fx1 + d.sill_ext, y0 - d.frame_w + 0.3)
    if shape != "round":
        parts.append(("trim", raise_(sill, d.sill_up, T, soft=0.5)))
        zone.append(sill)
    head = look.get("window_head", "flat_lintel")
    top = y1 + d.frame_w
    if shape == "arched" or head == "arch_keystone":
        if shape == "arched" or shape == "round":
            kw = d.frame_w * 1.6
            key = CS([[(cu - kw / 2, top - d.frame_w - 0.2), (cu + kw / 2, top - d.frame_w - 0.2), (cu + kw * 0.7, top + 1.8 * d.k),
                       (cu - kw * 0.7, top + 1.8 * d.k)]])
            parts.append(("trim", raise_(key, d.lintel_up, T, soft=0.3)))
            zone.append(key)
        elif shape != "round":
            lint = rect(fx0 - d.sill_ext * 0.5, top - 0.3, fx1 + d.sill_ext * 0.5, top + d.lintel_h)
            parts.append(("trim", raise_(lint, d.lintel_up, T, soft=0.4)))
            zone.append(lint)
    elif head == "pediment" and shape != "round":
        ph = min(0.32 * (fx1 - fx0), hi - top - 1.0)
        if ph > 3:
            ped = CS([[(fx0 - d.sill_ext * 0.6, top - 0.3), (fx1 + d.sill_ext * 0.6, top - 0.3), (cu, top + ph)]])
            ped = ped - CS([[(fx0 + 1.6 * d.k, top + 1.2 * d.k), (fx1 - 1.6 * d.k, top + 1.2 * d.k), (cu, top + ph - 1.6 * d.k)]])
            parts.append(("trim", raise_(ped, d.lintel_up, T, soft=0.3)))
            zone.append(CS([[(fx0 - d.sill_ext * 0.6, top - 0.3), (fx1 + d.sill_ext * 0.6, top - 0.3), (cu, top + ph)]]))
    elif head == "flat_lintel" and shape != "round":
        lint = rect(fx0 - d.sill_ext * 0.5, top - 0.3, fx1 + d.sill_ext * 0.5, top + d.lintel_h)
        parts.append(("trim", raise_(lint, d.lintel_up, T, soft=0.4)))
        zone.append(lint)
    # shutters, one each side, if there is room before the corner boards
    shut = look.get("shutters", "none")
    if shut != "none" and shape != "round":
        sw = 0.5 * w
        room_l, room_r = fx0 - sw - 0.6, fx1 + sw + 0.6
        if room_l > d.board_w + 1.5 and room_r < L - d.board_w - 1.5:
            sy0, sy1 = y0, y1
            for a, b in ((fx0 - sw - 0.6, fx0 - 0.6), (fx1 + 0.6, fx1 + sw + 0.6)):
                panel = rect(a, sy0, b, sy1)
                zone.append(panel)
                if shut == "louvred":
                    base = raise_(panel, 0.7, T)
                    slats, v = [], sy0 + 1.0
                    step = max(2.2, 2.4 * d.k)
                    inner = rect(a + 1.0 * d.k, sy0 + 1.0, b - 1.0 * d.k, sy1 - 1.0)
                    while v < sy1 - 1.0:
                        top_v = min(v + step, sy1 - 1.0)
                        strip = inner ^ rect(a - 1, v, b + 1, top_v)
                        wedge = along_u(CS([[(v, -0.01), (top_v, -0.01), (top_v, 0.1), (v, d.shutter_up - 0.7)]]), a - 1, b + 1)
                        slats.append(strip.extrude(d.shutter_up).translate((0, 0, -0.01)) ^ wedge)
                        v = top_v
                    frame_s = panel - inner
                    parts.append(("accent", base + raise_(frame_s, d.shutter_up, T) + union3(slats).translate((0, 0, T + 0.69))))
                else:
                    plank = raise_(panel, d.shutter_up, T, soft=0.3)
                    grooves = union2([rect(a + (b - a) * f - 0.25, sy0 + 0.8, a + (b - a) * f + 0.25, sy1 - 0.8) for f in (1 / 3, 2 / 3)])
                    plank = plank - grooves.extrude(1.0).translate((0, 0, T + d.shutter_up - 0.45))
                    parts.append(("accent", plank))
    # a window box with plants under the sill
    if look.get("window_boxes") and shape != "round":
        bx0, bx1 = fx0 - d.sill_ext * 0.4, fx1 + d.sill_ext * 0.4
        btop = y0 - d.frame_w - d.sill_h
        bbot = btop - d.box_h
        if bbot > lo + 1.0:
            box = rect(bx0, bbot, bx1, btop)
            parts.append(("accent", raise_(box, d.box_up, T, soft=0.4)))
            # leafy bumps across the top of the box, in front of it
            r = max(2.0, 2.6 * d.k)
            bumps = [CS.circle(r, 24).translate((x, btop - r * 0.3)) for x in np.arange(bx0 + r, bx1 - r * 0.5, r * 1.5)]
            leaves = union2([CS.circle(r, 24).translate((x, btop + r * 0.2)) for x in np.arange(bx0 + r, bx1 - r * 0.5, r * 1.5)]) ^ rect(bx0, bbot + 0.5, bx1, btop + r * 1.1)
            parts.append(("roof", raise_(leaves, d.leaf_up, T, soft=0.5)))
            dots = union2([CS.circle(r * 0.4, 16).translate((x, btop + r * 0.5)) for x in np.arange(bx0 + r * 1.7, bx1 - r, r * 3.0)])
            parts.append(("trim", raise_(dots ^ leaves, 0.6, T + d.leaf_up - 0.3)))
            zone.append(rect(bx0, bbot, bx1, btop + r * 0.3))
    return parts, union2(zone)


def _door_trim(cut, look, d, T, lo, hi):
    """The front door's (or a doorway's) frame and, over the front door, a canopy. Returns (parts, zone)."""
    from .dollhouse import GD
    x0, y0, x1, y1 = window_rect(cut)
    w, cu = x1 - x0, (x0 + x1) / 2
    parts, zone = [], []
    frame = (cut.offset(d.frame_w, MITER) - cut) - rect(x0 - w, -10, x1 + w, GD)
    parts.append(("trim", raise_(frame, d.frame_up, T, soft=0.4)))
    zone.append(cut.offset(d.frame_w, MITER))
    canopy = look.get("door_canopy", "none")
    top = y1 + d.frame_w
    reach = w / 2 + d.frame_w + 4.0 * d.k
    if canopy != "none" and top + 6 * d.k < hi:
        if canopy == "gabled":
            hh = min(0.3 * w, hi - top - 1.0)
            hood = CS([[(cu - reach, top), (cu + reach, top), (cu + reach, top + 2.2 * d.k), (cu, top + hh), (cu - reach, top + 2.2 * d.k)]])
        elif canopy == "curved":
            r_out = reach
            hood = (CS.circle(r_out, 64) - CS.circle(r_out - 3.0 * d.k, 64)).translate((cu, top - r_out * 0.35)) ^ rect(cu - reach, top, cu + reach, hi)
        else:
            hood = rect(cu - reach, top, cu + reach, top + 3.0 * d.k)
        hb = hood.bounds()
        hood = hood ^ rect(hb[0], hb[1], hb[2], min(hb[3], hi))
        parts.append(("roof", raise_(hood, d.canopy_up, T, soft=0.5)))
        # brackets under the ends
        bk = 3.5 * d.k
        for sgn in (-1, 1):
            xb = cu + sgn * (reach - 1.2 * d.k)
            br = CS([[(xb - 1.0 * d.k, top), (xb + 1.0 * d.k, top), (xb, top - bk)]], manifold3d.FillRule.NonZero)
            parts.append(("trim", raise_(br, d.canopy_up - 0.8, T)))
        zone.append(hood.offset(0.5, MITER))
    return parts, union2(zone)


def door_leaf_relief(flat, info, t, style, k):
    """Raised panels or plank lines on the outside face of a door that opens (it prints flat, outside face up)."""
    if style not in ("panelled", "plank"):
        return flat
    bb = flat.bounding_box()
    x0, y0, x1, y1 = bb[0] + t, bb[1] + 0.5, info["x_free"], bb[1] + info["h"]
    if style == "plank":
        grooves = [rect(x0 + (x1 - x0) * f - 0.25, y0 + 1.5, x0 + (x1 - x0) * f + 0.25, y1 - 3.0) for f in (0.25, 0.5, 0.75)]
        return flat - union2(grooves).extrude(1.0).translate((0, 0, t - 0.4))
    m = 2.6 * k
    mid = y0 + (y1 - y0) * 0.45
    panels = [rect(x0 + m, y0 + m, x1 - m, mid - m * 0.5), rect(x0 + m, mid + m * 0.5, x1 - m, y1 - m * 1.6)]
    face = flat.slice(t - 0.05)
    shapes = union2(panels) ^ face.offset(-m * 0.6, MITER)
    return flat + raise_(shapes, 0.6, t, soft=0.25)
