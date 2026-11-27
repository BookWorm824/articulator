"""Big chain pendant: finish a chunky head (or any relief model) made in Tripo into a pendant on a thick chain.

The flow is the owner's: ChatGPT draws the design, Tripo turns the picture into a 3D model, and Articulator does the
rest, always on a copy of the model:

  - lays it on its back, cuts the back flat and makes it the size asked for;
  - hollows it out, so a big pendant is light to wear and quicker to print (the hollow has a sloping roof, so it
    prints without supports);
  - colours it from the picture it was made from: the picture is lined up with the front of the model and the model
    is split into the picture's colours, each a thin skin on top of the body;
  - adds a thick Cuban chain, printed already joined on: a loop of twisted links laid round the pendant on the bed,
    each overlapping the next, hooked to a link that is part of the pendant's top.

Everything is worked out on this computer; neither the model nor the picture is sent anywhere.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import manifold3d
import numpy as np

from . import makers, models, repair
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Workshop"
FACES = {"auto": "Let Articulator choose", "front": "Its front (a standing model is tipped onto its back)", "top": "Its top (it lies as it is)"}
PICTURE_STYLE = ("A chunky, stylised 3D sculpted head for a big 3D-printed pendant, seen straight from the front, as a high-quality "
                 "render of the finished print: one solid piece with bold, smooth, rounded shapes and deep carved grooves between the "
                 "parts (no thin whiskers, hair strands or fine detail), the face well raised with big simple features, a strong "
                 "confident character. Printed in 3 or 4 solid filament colours, each part one clean matte colour, soft studio light "
                 "with gentle shading that shows the depth, no outlines, no text, no body, no chain, nothing else in the picture, "
                 "centred on a plain white background.")
SKIN_FLOOR = 1.2            # the hollow's floor: how much is left under it (mm)
FLAT_TOP = 0.55             # a round link's bar is cut flat this far above its middle (times its radius): the diamond-cut look
BED_CUT = 0.2               # and this much of the bar's thickness is cut off underneath, so each link stands on flat pads
FLAT_BAR = 0.30             # a flat-sided link's bar: this much of the chain's width across (any more and it jams) ...
FLAT_HIGH = 0.55            # ... and this much of that high: a low chain, about half as tall as it is wide, like the hype chains
LINK_SHAPES = {"flat": "Low and rounded (like the hype chains in the videos)", "round": "Round bars (a taller chain)"}
CHAIN_COLOURS = {"tops": "Tops of the links in the second colour (the hype-chain look)", "every_other": "Every other link in the second colour",
                 "one": "All one colour"}
TOP_BAND = 0.9              # with "tops", how deep the top colour goes down from the chain's top (times the bar's height)
HINGE_R = 3.0               # the bail's hinge knuckles: this radius (mm), lying on the bed; fixed, it never grows with the pendant
HINGE_ROOM = 2 * HINGE_R + 9.0    # how far below the chain the pendant hangs, to make room for the hinge and its tab (mm)
SLACK = 0.6                 # room along the chain between hooked ends (mm), so it can turn the loop's corners
TURN = 0.3                  # how far one link may turn from the next at the loop's corners (radians)


# ----------------------------------------------------------------------------
# The model, laid down and measured from above
# ----------------------------------------------------------------------------
def laid(solid, faces, size, flat):
    """The model lying on its back, the side that shows facing up, `size` mm on its longest side seen from above,
    with `flat` mm cut off underneath so the back is flat, its middle over the origin."""
    if faces == "auto":                                       # a standing head is taller than it is deep: show its front
        b = solid.bounding_box()
        faces = "front" if (b[5] - b[2]) > (b[4] - b[1]) else "top"
    if faces == "front":
        solid = solid.rotate((-90, 0, 0))                     # its front (-y) now faces up, its top towards +y
    b = solid.bounding_box()
    k = size / max(b[3] - b[0], b[4] - b[1])
    solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    if flat > 0:
        solid = solid.trim_by_plane((0, 0, 1), flat).translate((0, 0, -flat))
    return solid


def top_heights(solid, pitch):
    """How high the model's top is at each spot of a grid seen from above (0 where there is no model). Returns the
    grid's x positions, its y positions and the heights (rows go up the y positions)."""
    v, f = repair.from_manifold(solid)
    tri = v[f]
    b = solid.bounding_box()
    x0, y0 = b[0] - 3 * pitch, b[1] - 3 * pitch
    W, H = int((b[3] - b[0]) / pitch) + 7, int((b[4] - b[1]) / pitch) + 7
    dots = np.stack([(tri[:, :, 0] - x0) / pitch, (tri[:, :, 1] - y0) / pitch], axis=2)
    high = makers._paint(dots, tri[:, :, 2], np.zeros((len(tri), 3)), W, H, depth=True)
    xs, ys = x0 + (np.arange(W) + 0.5) * pitch, y0 + (np.arange(H) + 0.5) * pitch
    return xs, ys, np.where(np.isfinite(high), high, 0.0)


def under(xs, ys, heights, pitch):
    """Everything below a grid of heights, as one solid (reaching a little below the bed, so it cuts cleanly)."""
    from .pictures import heightfield
    # (a sheet under the whole grid keeps it one clean solid even where the heights are nothing)
    return heightfield((np.clip(heights[::-1], 0, None) + 1.0).astype(np.float32), pitch).translate((float(xs[0]), float(ys[0]), -1.0))


def hollowed(solid, wall, grid, pitch):
    """The model with its inside taken out, leaving a wall `wall` mm thick all round and a floor underneath. The
    hollow's roof never rises more gently than 45 degrees, so it prints without supports. `grid` is the model's top
    measured from above (see top_heights). Returns (the hollow model, how much was taken out in cubic mm)."""
    from scipy import ndimage
    xs, ys, top = grid
    r = int(math.ceil(wall / pitch))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    lowest = ndimage.minimum_filter(top, footprint=(xx * xx + yy * yy) <= r * r)      # the lowest the top gets within a wall's width
    roof = lowest - wall
    room = roof > SKIN_FLOOR + 1.0
    room = ndimage.binary_opening(room, iterations=2)
    if not room.any():
        return solid, 0.0
    slope = ndimage.distance_transform_edt(room) * pitch       # a roof that rises at 45 degrees from the hollow's edge
    roof = np.minimum(roof, SKIN_FLOOR + slope)
    space = np.where(room, np.clip(roof - SKIN_FLOOR, 0, None), 0.0)
    space = ndimage.gaussian_filter(space, 0.8) * room
    if space.max() < 1.5:
        return solid, 0.0
    hollow = under(xs, ys, space, pitch).translate((0, 0, SKIN_FLOOR)).trim_by_plane((0, 0, 1), SKIN_FLOOR + 0.02)
    return solid - hollow, float(space.sum() * pitch * pitch)


# ----------------------------------------------------------------------------
# Colours from the picture the model was made from
# ----------------------------------------------------------------------------
def coloured(solid, picture, inlay, grid, pitch):
    """Split the model into the picture's colours. `picture` is what the puzzle engine worked out from it: its outline
    and one flat shape for each colour. The picture is stretched to cover the model as seen from above. The colour that
    covers most becomes the body; each other colour is a skin `inlay` mm deep on top of it. `grid` is the model's top
    measured from above (see top_heights).
    Returns (body, [(colour number from 0, solid)], the body's colour number, how well picture and model line up 0-1)."""
    from . import puzzle
    xs, ys, top = grid
    shadow = solid.project()
    sb, ob = shadow.bounds(), picture["outline"].bounds()
    kx, ky = (sb[2] - sb[0]) / max(ob[2] - ob[0], 1e-6), (sb[3] - sb[1]) / max(ob[3] - ob[1], 1e-6)

    def place(cs):
        return cs.translate((-(ob[0] + ob[2]) / 2, -(ob[1] + ob[3]) / 2)).scale((kx, ky)).translate(((sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2))
    outline = place(picture["outline"])
    match = (outline ^ shadow).area() / max((outline + shadow).area(), 1e-6)
    regions = [place(r) for r in picture["regions"]]
    main = int(np.argmax([(r ^ shadow).area() for r in regions]))
    tall = solid.bounding_box()[5]
    deep = under(xs, ys, top - inlay, pitch)                  # all of the model that lies more than `inlay` below its top
    parts = []
    for c, region in enumerate(regions):
        if c == main:
            continue
        patch = puzzle._clean(region ^ shadow.offset(-0.3, ROUND))
        if patch.is_empty():
            continue
        part = (solid ^ extrude(patch, tall + 2.0, -1.0)) - deep
        if part.volume() > 2.0:
            parts.append((c, part))
    body = solid
    if parts:
        body = solid - M.batch_boolean([p for _, p in parts], manifold3d.OpType.Add)
    return body, parts, main, float(match)


# ----------------------------------------------------------------------------
# The chain: a loop of links round the pendant, printed already joined
# ----------------------------------------------------------------------------
def loop_path(w, h, r):
    """A loop with straight sides w and h long and corners of radius r, starting at the middle of its top and going
    round to the right. Returns (its length, a function giving where and which way it faces at a distance along it)."""
    runs = [("line", w / 2), ("turn", math.pi / 2 * r), ("line", h), ("turn", math.pi / 2 * r), ("line", w),
            ("turn", math.pi / 2 * r), ("line", h), ("turn", math.pi / 2 * r), ("line", w / 2)]
    total = sum(n for _, n in runs)

    def at(s):
        s = s % total
        x, y, ang = 0.0, 0.0, 0.0                             # at the top's middle, heading right
        for kind, n in runs:
            go = min(s, n)
            if kind == "line":
                x, y = x + go * math.cos(ang), y + go * math.sin(ang)
            else:                                             # a quarter turn to the right
                cx, cy = x + r * math.sin(ang), y - r * math.cos(ang)
                ang2 = ang - go / r
                x, y, ang = cx - r * math.sin(ang2), cy + r * math.cos(ang2), ang2
            s -= go
            if s <= 1e-9:
                break
        return x, y, ang
    return total, at


@dataclass(frozen=True)
class Links:
    """The sizes of a chain's links: their shape, length and width, the bar's width across and height, how far apart
    the links' middles are, how far their corners are lifted and lowered by the twist, what is cut off underneath, and
    the gap the joints need (all mm)."""
    shape: str
    L: float
    W: float
    bw: float
    bh: float
    pitch: float
    twist: float
    cut: float
    gap: float


def links_for(width, shape="flat"):
    """The links for a chain `width` mm wide. Each one overlaps the next by about half its length, its end bar sitting
    inside the next link with SLACK to spare; the twist is enough that where two links overlap, one lies over the other
    with the joints' gap to spare, along the chain and round the loop's corners."""
    from . import fidgets
    g = fidgets.moving_gap(0.15)
    if shape == "round":
        bar = width / 3.4
        L, W = max(5.4 * bar, 4 * bar + 3 * g + 2.0), max(3.4 * bar, 2 * bar + 2 * g + 1.5)
        return Links("round", L, W, bar, bar, L - 2 * bar - g - SLACK, 0.8 * bar + g + 0.2, BED_CUT * bar, g)
    W = float(width)
    bw = FLAT_BAR * W
    L = max(1.5 * W, 4 * bw + 3 * g + 2 * SLACK + 0.6)
    pitch = L - 2 * bw - g - SLACK
    return Links("flat", L, W, bw, FLAT_HIGH * bw, pitch, _flat_twist(round(W, 2), round(g, 3)), 0.12 * FLAT_HIGH * bw, g)


def turn_radius(links):
    """The tightest the chain may curve at the loop's corners (mm)."""
    return max(links.pitch / TURN, 50.0)


@functools.lru_cache(maxsize=64)
def _flat_twist(W, g):
    """The least twist a flat-sided link of a chain W mm wide needs, found by trying: two links one pitch apart, in a
    line and on the loop's tightest curve, must clear each other by the joints' gap (plus a little)."""
    bw = FLAT_BAR * W
    bh = FLAT_HIGH * bw

    def clear(T):
        links = Links("flat", max(1.5 * W, 4 * bw + 3 * g + 2 * SLACK + 0.6), W, bw, bh, 0.0, T, 0.0, g)
        links = Links(**{**links.__dict__, "pitch": links.L - 2 * bw - g - SLACK})
        k = one_link(links)
        R = turn_radius(links)

        def at(s):                                            # a straight run, turning into the tightest curve at 0
            if s <= 0:
                return k.translate((s, 0, 0))
            ang = s / R
            return k.rotate((0, 0, -math.degrees(ang))).translate((R * math.sin(ang), R * math.cos(ang) - R, 0))
        pairs = [(at(s), at(s + links.pitch)) for s in np.linspace(-links.pitch, 0.0, 5)] + [(at(R), at(R + links.pitch))]
        return min(a.min_gap(b, 3.0) for a, b in pairs) >= g + 0.05
    lo, hi = 0.4 * bh, 3.0 * bh
    if not clear(hi):
        return hi
    for _ in range(8):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if clear(mid) else (mid, hi)
    return hi + 0.03 * bh


@functools.lru_cache(maxsize=4)
def _puck(bw, bh):
    """One bead of a link's bar: a well-rounded top, short straight sides, and a 45 degree bevel underneath
    (so a raised bar prints without supports). Hulled along a path, they make a bar whose sides stand straight up
    whichever way it runs."""
    rb, c, e = bw / 2, min(0.32 * bw, 0.62 * bh), 0.35 * bw   # (a big bevel underneath and a well-rounded top let the links nest
                                                              #  close, so the chain is low: the printed chains in the videos are rounded)
    e = min(e, bh - c - 0.1)
    pts = [(0.0, 0.0), (rb - c, 0.0), (rb, c), (rb, bh - e)]
    pts += [(rb - e + e * math.cos(a), bh - e + e * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7)[1:]]
    pts += [(0.0, bh)]
    return M.revolve(CS([pts]), 32)


def _tube(points, r, closed=True, top=None):
    """A round bar of radius r along a path of points (x, y, z). Its underside is not a half circle but two 45 degree
    slopes down to a narrow flat, so it prints without supports and a bar lying on the bed stands on that flat. With
    `top`, its top is cut flat `top` times r above its middle. It never reaches further out than a square bar r * 2
    wide would."""
    pts = [tuple(float(v) for v in q) for q in points]
    if closed:
        pts.append(pts[0])
    foot = 0.414 * r                                          # (where the 45 degree slopes meet the bottom)
    ball = M.sphere(r, 28)
    if top is not None:
        ball = ball.trim_by_plane((0, 0, -1), -top * r)

    def drop(q):
        return [ball.translate(q), M.cylinder(0.02, foot, foot, 16).translate((q[0], q[1], q[2] - r))]
    pieces = [M.batch_hull(drop(q0) + drop(q1)) for q0, q1 in zip(pts, pts[1:])]
    return M.batch_boolean(pieces, manifold3d.OpType.Add)


def _round_rect(a, b, rc, step=1.0, arc=10):
    """Points round a rectangle with half sides a and b and corners of radius rc, starting at the middle of its right
    side and going anticlockwise; the straight parts are marked with a point every `step` mm."""
    out = []
    corners = [(a - rc, b - rc, 0.0), (-(a - rc), b - rc, 90.0), (-(a - rc), -(b - rc), 180.0), (a - rc, -(b - rc), 270.0)]
    for k, (cx, cy, start) in enumerate(corners):
        if k == 0:                                            # the right side's upper half, up to the first corner
            n = max(1, int((b - rc) / step))
            out += [(a, (b - rc) * i / n) for i in range(n)]
        for i in range(arc + 1):
            ang = math.radians(start + 90.0 * i / arc)
            out.append((cx + rc * math.cos(ang), cy + rc * math.sin(ang)))
        nx, ny = corners[(k + 1) % 4][:2] if k < 3 else (a - rc, -(b - rc))
        x0, y0 = out[-1]
        x1, y1 = (nx + rc * math.cos(math.radians(start + 90.0)), ny + rc * math.sin(math.radians(start + 90.0))) if k < 3 else (a, 0.0)
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(1, n)]
    return [q for i, q in enumerate(out) if math.dist(q, out[i - 1]) > 1e-6]


def one_link(links):
    """A Cuban chain link, its middle over the origin, lying along x: an oval ring, twisted like a propeller, as a real
    Cuban chain's links are. Its front end is tipped one way and its back end the other, so its left side rises from
    back to front and its right side falls. Every link is the same; laid along the chain each one overlaps the next by
    about half its length, its front lying over the next link's left side and under its right side, which hooks them
    together. A flat-sided link's bar is flat on top with rounded edges and straight sides; a round link's bar is round
    with its top cut flat (the diamond-cut look). Both stand on flat pads at their two lowest corners."""
    T = links.twist
    a, b = links.L / 2 - links.bw / 2, links.W / 2 - links.bw / 2
    if links.shape == "round":
        r = links.bw / 2
        flat = _round_rect(a, b, max(b - 0.5, 0.4 * links.bw))
        most = max(abs(x * y) for x, y in flat)
        link = _tube([(x, y, r + T + T * x * y / most) for x, y in flat], r, top=FLAT_TOP)
        return link.trim_by_plane((0, 0, 1), links.cut).translate((0, 0, -links.cut))
    flat = _round_rect(a, b, max(b - 0.5, 0.3 * links.bw))
    most = max(abs(x * y) for x, y in flat)
    bead = _puck(round(links.bw, 4), round(links.bh, 4))
    pts = [(x, y, T + T * x * y / most) for x, y in flat]
    pts.append(pts[0])
    pieces = [M.batch_hull([bead.translate(q0), bead.translate(q1)]) for q0, q1 in zip(pts, pts[1:])]
    link = M.batch_boolean(pieces, manifold3d.OpType.Add)
    if links.cut > 0:                                         # a little off the bottom: bigger feet on the bed
        link = link.trim_by_plane((0, 0, 1), links.cut).translate((0, 0, -links.cut))
    return link


def hinged_bail(spec, top_y, edge, neck_h):
    """The bail: the pendant's top link on a short bar to a hinge just below the chain, and the hinge's other half on a
    tab that joins the pendant's top edge. Everything lies flat on the bed and prints already joined: three knuckles
    along x (pendant, bail, pendant) with cone pins that print without supports. The pendant swings on it, so it hangs
    straight, face forward, whatever the slope of the chain (a pendant fixed to its link tips forward when worn).
    Returns (the pendant's half, the bail's half without the link)."""
    from . import fidgets
    g = fidgets.moving_gap(0.15)
    r = HINGE_R
    a = spec.L / 2 - spec.bw / 2
    xc, mid_w = 0.475 * a, 0.75 * a                           # (where the link's near side comes down to the bed)
    out_w = max(5.0, 0.55 * mid_w)
    y_h = top_y - spec.W / 2 - r - 2.0                       # the hinge's line, just clear of the chain
    side = top_y - spec.W / 2 + spec.bw / 2                  # the middle of the link's near side
    along = lambda length: M.cylinder(length, r, r, 48).rotate((0, 90, 0))      # noqa: E731  (a knuckle, along +x)
    m0, m1 = xc - mid_w / 2, xc + mid_w / 2
    outs = [(m0 - g - out_w, m0 - g), (m1 + g, m1 + g + out_w)]
    # the bail's half: the middle knuckle and a low bar up to the link's side
    bail = along(mid_w).translate((m0, y_h, r)) + M.cube((mid_w, side - y_h, neck_h)).translate((m0, y_h, 0))
    # the pendant's half: the outer knuckles on a tab that reaches down into the pendant's top edge, kept clear of the
    # middle knuckle by the gap all round
    low = min(edge - 3.0, y_h - r - g - 2.0)
    pend = M.cube((outs[1][1] - outs[0][0], (y_h - r - g) - low, 2 * r)).translate((outs[0][0], low, 0))
    for x0, x1 in outs:
        pend = pend + along(x1 - x0).translate((x0, y_h, r)) + M.cube((x1 - x0, y_h - low, 2 * r)).translate((x0, low, 0))
    rc = 0.55 * r                                             # cone pins from the outer knuckles into the middle one
    sock = rc + g * 1.414
    for face, direction in ((m0 - g, 1), (m1 + g, -1)):
        pin = M.cylinder(rc + g, rc, 0.01, 32).rotate((0, 90 * direction, 0)).translate((face - direction * 0.01, y_h, r))
        hole = M.cylinder(sock + g, sock, 0.01, 32).rotate((0, 90 * direction, 0)).translate((face, y_h, r))
        pend, bail = pend + pin, bail - hole
    return pend, bail


def chain_round(shadow, links, length, bed):
    """The chain's Cuban links, laid in a loop round a pendant whose shape seen from above is `shadow`, each one
    overlapping the next (an even number of them, so a two-colour chain alternates all the way round). The first link,
    at the middle of the loop's top, is the pendant's own. The loop is made as wide as the pendant needs (or the bed
    allows) and the pendant hangs far enough below its top that the chain's corners clear it by 3 mm everywhere.
    Returns (the links, the loop's length, how high the top link's middle is, a note or None)."""
    L, W, step = links.L, links.W, links.pitch
    pitch = 2 * step                                          # (a pair of links)
    r = turn_radius(links)
    sb = shadow.bounds()
    half_w = max(abs(sb[0]), abs(sb[2]))
    w = max(2 * (half_w + W / 2 + 6.0) - 2 * r, 2 * L, 2 * half_w + 8.0 - r)       # clear of its sides, and its top corners if there's room
    w_most = h_most = float("inf")
    if bed:                                                   # no bigger than the printer
        w_most, h_most = bed[0] - 4.0 - W - 2 * r, bed[1] - 4.0 - W - 2 * r
        if 2 * (half_w + W / 2 + 6.0) - 2 * r > w_most + 1e-6:
            return [], 0.0, sb[3] + 4.0 + W / 2, "too big"
        w = min(w, w_most)
    note, found = None, None
    for gap in np.arange(HINGE_ROOM, 90.0, 2.0):              # hang the pendant lower until the chain's corners clear it
        top_y = sb[3] + gap + W / 2
        h_min = max(top_y - sb[1] + W / 2 + 8.0 - 2 * r, L)
        h = max((length - 2 * math.pi * r) / 2 - w, h_min)
        if h_min > h_most + 1e-6:
            break
        if h > h_most:
            h, note = h_most, "shorter"
        pairs = int(round((2 * (w + h) + 2 * math.pi * r) / pitch))
        h += (pairs * pitch - (2 * (w + h) + 2 * math.pi * r)) / 2          # so a whole number of links goes round exactly
        if h < h_min - 1e-6:
            pairs += 1
            h = (pairs * pitch - 2 * math.pi * r) / 2 - w
        if h > h_most + 1e-6:
            pairs -= 1
            h = (pairs * pitch - 2 * math.pi * r) / 2 - w
            if h < h_min - 1e-6:
                continue
        inside = makers.rounded_rect(w + 2 * r, h + 2 * r, r).offset(-(W / 2 + 3.0), ROUND).translate((0, top_y - (h + 2 * r) / 2))
        below = shadow - CS.square((L * 0.9, sb[3] - sb[1] + 200.0)).translate((-L * 0.45, sb[3] - 2.0))     # (but for where its neck goes up)
        if (below - inside).area() < 0.05:
            found = (w, h, pairs, top_y)
            break
    if found is None:
        return [], 0.0, sb[3] + 4.0 + W / 2, "too big"
    w, h, pairs, top_y = found
    total, at = loop_path(w, h, r)
    link0 = one_link(links)

    def put(s):
        x, y, ang = at(s)
        return link0.rotate((0, 0, math.degrees(ang))).translate((x, y + top_y, 0))
    return [put(k * step) for k in range(2 * pairs)], total, top_y, note


def whole(solid, least=0.5):
    """A solid without the specks cutting it up can leave behind (pieces smaller than `least` cubic mm)."""
    bits = solid.decompose()
    if len(bits) <= 1:
        return solid
    keep = [p for p in bits if p.volume() >= least]
    return M.compose(keep) if keep else M()


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def big_pendant(s, output, folder=None, bed=None):
    from .pictures import worked_out
    made = Made()
    try:
        solid = models.load(s["model"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    solid = laid(solid, s["faces"], s["size"], s["flat"])
    if solid.is_empty():
        made.warnings.append("Cutting the back flat took the whole model away. Flatten the back by less.")
        return made
    b = solid.bounding_box()
    wide, high, thick = b[3] - b[0], b[4] - b[1], b[5]
    full = solid.volume()
    pitch = max(0.4, max(wide, high) / 380)                   # how fine the model is measured from above
    grid = top_heights(solid, pitch) if (s["colour"] or s["hollow"]) else None
    # --- colours, from the picture the model was made from
    parts, palette, body_slot, link_slot = [], None, int(s["slot"]), int(s["chain_slot"])
    if s["colour"]:
        picture = worked_out(s, folder, made, max(wide, high), int(s["colours"]))
        body, skins, main, match = coloured(solid, picture, s["inlay"], grid, pitch)
        palette = list(picture["palette"])
        made.palette = palette
        body_slot = main + 1
        parts = [(c + 1, part) for c, part in skins]
        shares = sorted(((part.volume(), c) for c, part in parts), reverse=True)
        link_slot = shares[0][1] if (s["chain_colour"] != "one" and shares) else body_slot
        if match < 0.8:
            made.warnings.append(f"The picture and the model only line up {match * 100:.0f}%. For colours in the right places, use the very "
                                 "picture the model was made from, with its front facing you.")
    else:
        body = solid
    # --- hollow it out
    taken = 0.0
    if s["hollow"]:
        body, taken = hollowed(body, max(s["wall"], s["inlay"] + 0.6 if s["colour"] else s["wall"]), grid, pitch)
        if taken <= 0:
            made.notes.append("It is too thin to hollow out, so it was left solid.")
    # --- the link on the pendant's top, and the chain that hooks to it
    from . import fidgets
    shadow = solid.project()
    spec = links_for(s["chain_w"], s["link_shape"])
    L, W, g = spec.L, spec.W, spec.gap
    strip = shadow ^ CS.square((spec.bw * 4, high + 2)).translate((-spec.bw * 2, b[1] - 1))
    edge = strip.bounds()[3] if not strip.is_empty() else b[4]              # the pendant's top edge, at its middle
    top_y = b[4] + HINGE_ROOM + W / 2                                      # the link lies above the pendant, room for the hinge between
    links, total = [], 0.0
    if s["chain"]:
        links, total, top_y, note = chain_round(shadow, spec, s["chain_len"], bed)
        if note == "too big":
            made.warnings.append("The chain can't go round the pendant on your printer's bed at this size. Make the pendant smaller, "
                                 "or turn the chain off: the pendant keeps the link on top, for a chain of your own.")
    if not links:                                             # no chain: the pendant still gets its link
        links, total = [one_link(spec).translate((0, top_y, 0))], 0.0
    # the bail: the top link on a low bar (where the link's near side comes down to the bed; the next links' sides lie
    # over its other half), hinged to a tab on the pendant's top edge, so the pendant hangs straight when worn
    neck_h = min(spec.twist - spec.cut - g - 0.3, max(thick * 0.6, 3.0))
    tab, bail_bar = hinged_bail(spec, top_y, edge, neck_h)
    tops = [None] * len(links)
    if s["chain"] and s["chain_colour"] == "tops":            # each link's highest part, the top band of the whole chain, in the second colour
        cut = one_link(spec).bounding_box()[5] - TOP_BAND * spec.bh
        above = M.cube((4000.0, 4000.0, 200.0)).translate((-2000.0, -2000.0, cut))     # (one cut for both, so they join back as one)
        tops = [k ^ above for k in links]
        links = [k - above for k in links]
    body = body + tab                                         # the hinge's tab is part of the pendant
    bail = links[0] + bail_bar                                # the top link is part of the bail
    if total > 0:
        made.notes.append(f"The chain is {total:.0f} mm round ({total / 25.4:.0f} in), in {len(links) - 1} Cuban links {W:.0f} mm wide, printed already joined "
                          "to the pendant, each link lying over the next: when it has cooled, bend each joint a few times to free it. It goes on over your "
                          "head. A brim helps the links stay down while they print."
                          + (" It is as long as fits on your printer's bed, a little shorter than asked for." if note == "shorter" else "")
                          + (f" The tops of the links (the top {TOP_BAND * spec.bh:.1f} mm) print in the chain's second colour, so they stand out like a hype "
                             "chain's." if s["chain_colour"] == "tops" else ""))
        if total < 600:
            made.warnings.append(f"A chain {total:.0f} mm round may not go over a head. Make the pendant smaller, or ask for a longer chain.")
    else:
        made.notes.append("A link on top takes a chain of your own: a link of it hooks under and over the bar at either end.")
    made.notes.append("The pendant hangs from a hinged bail (printed already joined, like the hype chains in the videos): it swings, so the "
                      "face hangs straight and faces forward instead of tipping down with the chain. Bend the hinge a few times when it has cooled.")
    if not s["colour"]:
        link_slot = int(s["chain_slot"]) if s["chain_colour"] != "one" else body_slot
    made.add(body_slot, body, "pendant")
    made.add(body_slot, bail, "bail")
    for slot, part in parts:
        made.add(slot, part, f"colour {slot}")
    for k, link in enumerate(links[1:], 1):
        made.add(link_slot if (k % 2 and s["chain_colour"] == "every_other") else body_slot, link, f"chain link {k}")
    for k, top in enumerate(tops):
        if top is not None and not top.is_empty():
            made.add(link_slot, top, f"top of chain link {k}")
    # everything together, in the middle of the bed
    allb = np.array([sol.bounding_box() for _, sol, _ in made.solids])
    mid = ((allb[:, 0].min() + allb[:, 3].max()) / 2, (allb[:, 1].min() + allb[:, 4].max()) / 2)
    made.solids = [(slot, sol.translate((-mid[0], -mid[1], 0)), name) for slot, sol, name in made.solids]
    made.view = "top"
    span = (allb[:, 3].max() - allb[:, 0].min(), allb[:, 4].max() - allb[:, 1].min())
    if bed and (span[0] > bed[0] or span[1] > bed[1]):
        made.warnings.append(f"All together it is {span[0]:.0f} x {span[1]:.0f} mm, bigger than your printer's bed. Make the pendant smaller.")
    # --- what to say
    if thick > 0.4 * max(wide, high):
        made.warnings.append(f"It is {thick:.0f} mm thick, which is a lot to wear. A pendant works best from a head or a flat-backed design; "
                             "for a whole figure, flatten the back by more so only its front is kept.")
    made.notes.insert(0, f"The pendant is {wide:.0f} x {high:.0f} mm and {thick:.0f} mm thick, lying on its flat back. Your model file isn't changed.")
    if taken > 0:
        made.notes.append(f"It is hollow: {taken / 1000:.0f} cubic cm taken out of {full / 1000:.0f}, leaving walls {max(s['wall'], s['inlay'] + 0.6 if s['colour'] else s['wall']):g} mm "
                          "thick, so it is light to wear. The hollow's roof slopes, so it prints without supports.")
    if palette:
        made.notes.append(f"Its {len(parts) + 1} colours come from the picture: " + ", ".join(
            f"filament {c + 1}" for c in sorted({body_slot - 1} | {slot - 1 for slot, _ in parts})) + f". Each colour is a skin {s['inlay']:g} mm deep on the "
            "body, so the sides of raised parts show the body's colour.")
    return made


TEMPLATES = {
    "big_pendant": {
        "title": "Big chain pendant", "group": GROUP, "outputs": ["3d"], "build": big_pendant, "needs_folder": True,
        "picture_style": PICTURE_STYLE,
        "about": "Finish a chunky head made in Tripo into a big pendant: flat back, hollow so it's light, coloured from the picture it "
                 "was made from, on a thick Cuban chain printed already joined on.",
        "fields": [F("model", "Your model (from Tripo)", "model", "sample:bear"), MM("size", "Pendant size (longest side)", 125, 40, 250),
                   CHOICE("faces", "Which side shows", "auto", FACES), MM("flat", "Flatten the back by", 0, 0, 30, step=0.5),
                   CHECK("colour", "Colour it from the picture it was made from", True),
                   when(F("picture", "The picture (the one you gave Tripo)", "picture", "sample:bear_colour"), colour=[True]),
                   when(F("colours", "Colours", "number", 3, min=2, max=6, step=1), colour=[True]),
                   when(MM("inlay", "How deep the colours go", 1.4, 0.6, 4, step=0.2), colour=[True]),
                   CHECK("hollow", "Hollow inside (light to wear, quicker to print)", True),
                   when(MM("wall", "Wall thickness", 2.4, 1.6, 6, step=0.2), hollow=[True]),
                   CHECK("chain", "A thick Cuban chain, printed joined on", True),
                   when(MM("chain_len", "Chain length (all the way round)", 720, 600, 1200, step=10), chain=[True]),
                   when(MM("chain_w", "Chain width", 24, 10, 30, step=1), chain=[True]),
                   when(CHOICE("link_shape", "Link shape", "flat", LINK_SHAPES), chain=[True]),
                   when(CHOICE("chain_colour", "Chain colours", "tops", CHAIN_COLOURS), chain=[True]),
                   when(SLOT("slot", "Pendant colour", 4), colour=[False]), when(SLOT("chain_slot", "Chain's second colour", 1), colour=[False])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
