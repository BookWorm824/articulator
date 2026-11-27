"""The maker library: templates you can change, for 3D printing, laser cutting, or both (the plan: articulator-plan-makers.md).

A template is a small recipe on top of a shared engine:
  - flat shapes (manifold3d CrossSections, in mm): text from any font (text2d), backing shapes, outlines
  - 3D:    flat shapes stood up into solids, each on a filament (slot 1-8) -> STL and a colour 3MF for the AMS
  - laser: flat shapes as LightBurn layers -> SVG and DXF.  red = cut, blue = score, black = engrave

Each template says which of the two it can make. Every template is "changeable": you type the words, pick the font,
the size and the shape, and it is rebuilt.
"""
from __future__ import annotations

import math
from pathlib import Path

import manifold3d
import numpy as np

from . import colors, text2d

CS = manifold3d.CrossSection
LASER_COLOURS = {"cut": "#FF0000", "score": "#0000FF", "engrave": "#000000"}
LASER_ACI = {"cut": 1, "score": 5, "engrave": 7}            # the same colours as DXF colour numbers
GROUPS = ["Names and text", "Puzzles", "Laser only"]


# ----------------------------------------------------------------------------
# Flat shapes
# ----------------------------------------------------------------------------
def empty():
    return CS()


def poly(pts):
    """A flat shape from a list of points, filled whichever way round the points run."""
    return CS([[(float(x), float(y)) for x, y in pts]], manifold3d.FillRule.NonZero)


def union(*shapes):
    shapes = [s for s in shapes if s is not None and not s.is_empty()]
    if not shapes:
        return CS()
    return CS.batch_boolean(shapes, manifold3d.OpType.Add) if len(shapes) > 1 else shapes[0]


def size_of(cs):
    b = cs.bounds()
    return b[2] - b[0], b[3] - b[1]


def centred(cs):
    b = cs.bounds()
    return cs.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))


def rounded_rect(w, h, r):
    r = max(0.0, min(r, w / 2 - 0.01, h / 2 - 0.01))
    if r <= 0.01:
        return CS.square((w, h), True)
    return CS.square((w - 2 * r, h - 2 * r), True).offset(r, manifold3d.JoinType.Round, circular_segments=64)


def circle(d):
    return CS.circle(d / 2, 128)


def oval(w, h):
    return CS.circle(0.5, 128).scale((w, h))


def heart(w, h):
    pts = []
    for t in np.linspace(0, 2 * math.pi, 200, endpoint=False):
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((x, y))
    cs = poly(pts)
    bw, bh = size_of(cs)
    return centred(cs.scale((w / bw, h / bh)))


def printable_hollow(cs, step=0.5, bridge=8.0):
    """A hollow (a flat side-view shape, y up) cut down so it prints with no supports: every ceiling becomes a tent whose
    sides rise at 45 degrees to a peak no wider than `bridge` mm (which bridges cleanly). Below a tent the hollow keeps
    its full shape. Use it for hollows inside things printed standing up, such as the inside of a riser's steps."""
    if cs.is_empty():
        return cs
    b = cs.bounds()
    levels = np.arange(b[3] - step, b[1] - step, -step)
    prev = []                                                  # the hollow's spans one step higher: [(x0, x1)]
    strips = []
    for y in levels:
        band = (cs ^ CS.square((b[2] - b[0] + 2, step)).translate((b[0] - 1, y))).decompose()
        spans = []
        for piece in band:
            pb = piece.bounds()
            x0, x1 = pb[0], pb[2]
            if x1 - x0 < 0.2:
                continue
            allowed = [(max(x0, a - step), min(x1, c + step)) for a, c in prev]            # 45 degrees wider than above
            mid = (x0 + x1) / 2
            allowed.append((max(x0, mid - bridge / 2), min(x1, mid + bridge / 2)))           # or a new peak, short enough to bridge
            allowed.sort()
            merged = []
            for a, c in allowed:
                if c - a <= 0:
                    continue
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], c))
                else:
                    merged.append((a, c))
            spans += merged
        strips += [CS.square((c - a, step + 0.01)).translate((a, y)) for a, c in spans]
        prev = spans
    return union(*strips) if strips else CS()


def star(w, h, points=5, inner=0.5):
    pts = []
    for i in range(points * 2):
        r = 1.0 if i % 2 == 0 else inner
        a = math.pi / 2 + i * math.pi / points
        pts.append((r * math.cos(a), r * math.sin(a)))
    cs = poly(pts)
    bw, bh = size_of(cs)
    return centred(cs.scale((w / bw, h / bh)))


def scalloped(w, h, bumps=None):
    """An oval with a scalloped (bumpy) edge."""
    n = bumps or max(10, int(round((w + h) / 9)))
    base = oval(w * 0.9, h * 0.9)
    ring = [CS.circle(min(w, h) * 0.1 + (w + h) * 0.02, 48).translate((w * 0.45 * math.cos(2 * math.pi * i / n), h * 0.45 * math.sin(2 * math.pi * i / n)))
            for i in range(n)]
    return union(base, *ring)


def tag(w, h):
    """A luggage-tag shape: a rounded rectangle with its left end cut to a point."""
    cut = min(h / 2, w * 0.25)
    pts = [(-w / 2 + cut, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2 + cut, h / 2), (-w / 2, 0)]
    return poly(pts).offset(-1.0, manifold3d.JoinType.Round).offset(1.0, manifold3d.JoinType.Round, circular_segments=48)


def plaque(w, h):
    """A plaque: a rectangle with scooped-in corners."""
    r = min(w, h) * 0.18
    body = CS.square((w, h), True)
    for sx in (-1, 1):
        for sy in (-1, 1):
            body = body - CS.circle(r, 64).translate((sx * w / 2, sy * h / 2))
    return body


BACKINGS = {"outline": "Follows the letters", "rounded": "Rounded rectangle", "rectangle": "Rectangle", "oval": "Oval",
            "circle": "Circle", "heart": "Heart", "star": "Star", "scalloped": "Scalloped", "tag": "Tag", "plaque": "Plaque",
            "none": "No backing"}


def backing(kind, text_cs, border):
    """The piece the words sit on: either following the letters, or a shape that fits round them with `border` to spare."""
    tw, th = size_of(text_cs)
    if kind == "outline":
        return text_cs.offset(border, manifold3d.JoinType.Round, circular_segments=48)
    if kind == "none":
        return CS()
    w, h = tw + 2 * border, th + 2 * border
    if kind == "rounded":
        return rounded_rect(w, h, min(w, h) * 0.2)
    if kind == "rectangle":
        return CS.square((w, h), True)
    if kind == "oval":
        return oval(w * 1.25, h * 1.35)
    if kind == "circle":
        d = math.hypot(tw, th) + 2 * border
        return circle(d)
    if kind == "heart":
        return heart(w * 1.45, h * 2.1).translate((0, -h * 0.15))
    if kind == "star":
        return star(w * 1.6, h * 2.6, 5, 0.55).translate((0, -h * 0.1))
    if kind == "scalloped":
        return scalloped(w * 1.2, h * 1.35)
    if kind == "tag":
        return tag(w * 1.25 + h * 0.6, h * 1.2).translate((-h * 0.3, 0))
    if kind == "plaque":
        return plaque(w * 1.1, h * 1.25)
    return CS()


def hole_at(shape, where, d, wall):
    """A hanging hole on its own little tab just outside the shape, so it never cuts into the words."""
    if where == "none" or shape.is_empty():
        return shape
    b = shape.bounds()
    r = d / 2
    ring = r + wall
    if where == "top":
        # the edge right above the middle may dip (a heart): the tab reaches down to wherever the edge really is there
        cx = (b[0] + b[2]) / 2
        strip = shape ^ CS.square((2 * ring, b[3] - b[1] + 2)).translate((cx - ring, b[1] - 1))
        edge = strip.bounds()[3] if not strip.is_empty() else b[3]
        cy = edge + r * 0.6
        tab = union(CS.circle(ring, 128).translate((cx, cy)), CS.square((2 * ring, cy - edge + 2 * wall)).translate((cx - ring, edge - 2 * wall)))
        return union(shape, tab) - CS.circle(r, 64).translate((cx, cy))
    if where == "left":
        cx, cy = b[0] - r * 0.6, (b[1] + b[3]) / 2
        tab = union(CS.circle(ring, 128).translate((cx, cy)), CS.square((ring + r * 0.6 + wall, 2 * ring)).translate((cx, cy - ring)))
        return union(shape, tab) - CS.circle(r, 64).translate((cx, cy))
    if where == "corners":                               # two holes inside the top corners (signs on a cord)
        for sx in (-1, 1):
            cx = (b[0] + ring + wall) if sx < 0 else (b[2] - ring - wall)
            shape = shape - CS.circle(r, 64).translate((cx, b[3] - ring - wall))
        return shape
    return shape


# ----------------------------------------------------------------------------
# Finishing touches: the things that make a name look like a finished product
# ----------------------------------------------------------------------------
def bolder(cs, weight):
    """Fatten (or thin, if negative) every letter by `weight` mm, keeping the corners round."""
    if not weight or cs.is_empty():
        return cs
    return cs.offset(float(weight), manifold3d.JoinType.Round, circular_segments=48)


def _dense(cs, step=0.5):
    """The same shape with extra points along every long straight edge, so it bends smoothly when curved."""
    out = []
    for poly in cs.to_polygons():
        poly = np.asarray(poly, dtype=float)
        if len(poly) < 3:
            continue
        pts = []
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            pts += [tuple(a + (b - a) * k / n) for k in range(n)]
        out.append(pts)
    return CS(out, manifold3d.FillRule.Positive) if out else CS()


def curved(cs, amount):
    """Bend the words round an arc. amount: -100 to 100; 100 bends them round half a circle like a smile, -100 like a frown."""
    if not amount or cs.is_empty():
        return cs
    cs = centred(cs)
    w, h = size_of(cs)
    angle = math.radians(float(amount) / 100 * 180)
    radius = w / angle

    def bend(p):
        x, y = p[0], p[1]
        t = x / radius
        r = radius - y
        return (r * math.sin(t), radius - r * math.cos(t))
    return centred(_dense(cs, max(0.3, min(w, h) / 80)).warp(bend))


def blob(cs, border, smooth=True, one_piece=True, straight=False):
    """An outline round the words that flows round the whole name as one soft shape, without dipping in between letters.
    one_piece: if lines or words sit too far apart to touch, the gap between them is filled smoothly so the outline is
    always a single piece (a backing with loose bits would fall apart)."""
    if cs.is_empty():
        return cs
    if not smooth:
        out = cs.offset(border, manifold3d.JoinType.Round, circular_segments=160)
    else:
        # close up the dips between and under letters with a big soft curve, so the outline flows instead of wobbling
        b0 = cs.bounds()
        # the outline follows the letters with an even border, and only the narrow gaps between letters are filled in
        fill = max(border * 1.4, 1.0)
        out = cs.offset(border + fill, manifold3d.JoinType.Round, circular_segments=240).offset(-fill, manifold3d.JoinType.Round, circular_segments=240)
        if straight:
            # letters that are all one height (capitals) leave tiny wobbles along the top and bottom: run those edges
            # straight. But if straightening would add much more backing (tall and short letters, tails), it stops
            # following the name and turns into a shapeless lump, so then the outline is left hugging the letters.
            flat = cs.offset(border + 150.0, manifold3d.JoinType.Round, circular_segments=480).offset(-150.0, manifold3d.JoinType.Round, circular_segments=480)
            if flat.area() <= out.area() * 1.06:
                out = flat
        out = out.simplify(0.01)
    if one_piece and len(out.decompose()) > 1:
        out = _connect(out, border)
    return out


def stacked(text, font, letter_mm, clearance, spacing=0.0):
    """Lines of words stacked as close as they'll go without any letter of one line touching the line above:
    a script's long tails (the p and y of "Happy") tuck in beside the next line's letters instead of running into them."""
    lines = [ln for ln in str(text).replace("\r", "").split("\n") if ln.strip()]
    placed = None
    for ln in lines:
        cs = centred(text2d.text_shape(ln, font, letter_mm, spacing=spacing))
        if cs.is_empty():
            continue
        if placed is None:
            placed = cs
            continue
        lo_y = placed.bounds()[1]
        y = lo_y + letter_mm * 0.35 - cs.bounds()[3]           # start with the lines overlapping a little, then move down
        grown = placed.offset(clearance / 2, manifold3d.JoinType.Round)
        while True:
            here = cs.translate((0, y))
            if (grown ^ here.offset(clearance / 2, manifold3d.JoinType.Round)).is_empty():
                break
            y -= letter_mm * 0.04
        placed = union(placed, here)
    return centred(placed) if placed is not None else CS()


def thinnest(cs, most=1.6):
    """Roughly how wide the thinnest strokes of some letters are, in mm (up to `most`): the hairlines of an elegant
    font. Found by seeing how much of the shape survives being shrunk and grown back."""
    if cs.is_empty():
        return most
    area, round_ = cs.area(), manifold3d.JoinType.Round
    lo, hi = 0.0, most / 2
    for _ in range(6):
        r = (lo + hi) / 2
        kept = cs.offset(-r, round_).offset(r, round_).area()
        lo, hi = (r, hi) if kept > area * 0.985 else (lo, r)
    return 2 * lo


def sturdy(cs, least=0.9):
    """Letters fattened just enough that their thinnest strokes are `least` mm wide, so fine fonts still print."""
    thin = thinnest(cs, least)
    return bolder(cs, (least - thin) / 2) if thin < least - 0.05 else cs


SMALL_FONT = "Poppins SemiBold"       # for small supporting lines: plain, even strokes that still print when small
LAYOUTS = {"first": "First line big, the rest small", "last": "Last line big, the rest small", "same": "All lines the same size"}


def lockup(text, font, letter_mm, layout="first", weight=0.0, small=0.36, rules=True, spacing=0.0):
    """Lines of words set the way a sign maker would: one line big in the chosen font, the others small, in evenly
    spaced capitals, with a short rule either side of the small line next to the big one. `layout`: which line is the
    big one ("first" or "last"), or "same" for plain stacked lines. `letter_mm` is the big line's capital height;
    `weight` fattens the big line (the small ones a little less). One line, or "same", gives plain stacked words."""
    lines = [ln.strip() for ln in str(text).replace("\r", "").split("\n") if ln.strip()]
    if len(lines) < 2 or layout not in ("first", "last"):
        return bolder(stacked(text, font, letter_mm, letter_mm * 0.12, spacing), weight)
    at = 0 if layout == "first" else len(lines) - 1
    head = bolder(centred(text2d.text_shape(lines[at], font, letter_mm, spacing=spacing)), weight)
    if head.is_empty():
        return bolder(stacked(text, font, letter_mm, letter_mm * 0.12, spacing), weight)
    small_font = SMALL_FONT if SMALL_FONT in text2d.fonts() else font
    s = max(letter_mm * small, min(letter_mm * 0.55, 3.6))        # the small lines' capital height
    clear = letter_mm * 0.2
    round_ = manifold3d.JoinType.Round
    placed = head
    grown = head.offset(clear / 2, round_)
    hw = size_of(head)[0]

    def small_line(words):
        cs = centred(text2d.text_shape(words.upper(), small_font, s, spacing=0.14))
        w = size_of(cs)[0] if not cs.is_empty() else 0.0
        if w > hw:                                       # a long small line: shrink it towards the big line's width
            k = max(hw / w, 0.72)
            cs = cs.scale((k, k))
        return bolder(cs, weight * 0.4)

    def settle(cs, down, y):
        """Slide a small line towards the big one from where it overlaps, until it is `clear` away from everything."""
        step = letter_mm * 0.03 * (-1 if down else 1)
        for _ in range(400):
            here = cs.translate((0, y))
            if (grown ^ here.offset(clear / 2, round_)).is_empty():
                return here
            y += step
        return cs.translate((0, y))

    def flank(line):
        """Two short rules level with the middle of a small line, if there is room for them beside it."""
        b = line.bounds()
        w, mid, pad = b[2] - b[0], (b[1] + b[3]) / 2, s * 0.55
        length = min((hw - w) / 2 - pad, s * 2.4)
        if not rules or length < s * 0.9:
            return CS()
        t = max(0.6, s * 0.13)
        bar = rounded_rect(length, t, t / 2)
        both = union(bar.translate((-(w / 2 + pad + length / 2), mid)), bar.translate((w / 2 + pad + length / 2, mid)))
        return both if (grown ^ both.offset(clear / 3, round_)).is_empty() else CS()

    for k, row in enumerate(range(at + 1, len(lines))):          # small lines under the big one, nearest first
        cs = small_line(lines[row])
        if cs.is_empty():
            continue
        here = settle(cs, True, placed.bounds()[1] + letter_mm * 0.4 - cs.bounds()[3])
        extra = flank(here) if k == 0 else CS()
        placed = union(placed, here, extra) if not extra.is_empty() else union(placed, here)
        grown = placed.offset(clear / 2 if k == 0 else s * 0.22, round_)
        clear = clear if k == 0 else clear
    first_above = True
    for row in range(at - 1, -1, -1):                            # small lines over the big one, nearest first
        cs = small_line(lines[row])
        if cs.is_empty():
            continue
        here = settle(cs, False, placed.bounds()[3] - letter_mm * 0.4 - cs.bounds()[1])
        extra = flank(here) if first_above else CS()
        first_above = False
        placed = union(placed, here, extra) if not extra.is_empty() else union(placed, here)
        grown = placed.offset(clear / 2, round_)
    return centred(placed)


def _connect(out, border):
    """Join the separate pieces of an outline with straight, wide bands behind the words, then round the joins off:
    lines one above the other share a band as wide as where they overlap; words side by side share a band at mid-height."""
    for _ in range(12):
        parts = out.decompose()
        if len(parts) < 2:
            break
        boxes = [np.asarray(q.bounds()) for q in parts]
        best = None
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = boxes[i], boxes[j]
                gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
                gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
                d = math.hypot(gx, gy)
                if best is None or d < best[0]:
                    best = (d, a, b)
        _, a, b = best
        overlap_x = min(a[2], b[2]) - max(a[0], b[0])
        overlap_y = min(a[3], b[3]) - max(a[1], b[1])
        if overlap_x >= overlap_y:                        # one above the other: a band down between them
            narrow = min(a[2] - a[0], b[2] - b[0])
            w = max(min(overlap_x, narrow) * 0.7, border * 4)
            cx = (max(a[0], b[0]) + min(a[2], b[2])) / 2
            y0, y1 = min(a[3], b[3]) - border * 2, max(a[1], b[1]) + border * 2
            band = CS.square((w, max(y1 - y0, 0.1))).translate((cx - w / 2, min(y0, y1)))
        else:                                             # side by side: a band across between them
            low = min(a[3] - a[1], b[3] - b[1])
            h = max(min(overlap_y, low) * 0.6, border * 4)
            cy = (max(a[1], b[1]) + min(a[3], b[3])) / 2
            x0, x1 = min(a[2], b[2]) - border * 2, max(a[0], b[0]) + border * 2
            band = CS.square((max(x1 - x0, 0.1), h)).translate((min(x0, x1), cy - h / 2))
        out = union(out, band)
    soft = max(border * 1.5, 1.0)
    return out.offset(soft, manifold3d.JoinType.Round, circular_segments=48).offset(-soft, manifold3d.JoinType.Round, circular_segments=48)


def with_loop(shape, where, hole_d, wall=2.4):
    """A ring loop (left, right or top) blended into the shape with a smooth curve where they meet, and its hole."""
    if where == "none" or shape.is_empty():
        return shape
    b = shape.bounds()
    r = hole_d / 2
    ring = r + wall
    if where in ("left", "right"):
        cy = (b[1] + b[3]) / 2
        side = b[0] if where == "left" else b[2]
        strip = shape ^ CS.square((b[2] - b[0] + 2, 2 * ring * 0.8)).translate((b[0] - 1, cy - ring * 0.8))
        if not strip.is_empty():                             # where the shape's edge really is, level with the loop
            side = strip.bounds()[0] if where == "left" else strip.bounds()[2]
        cx = side - r * 0.5 if where == "left" else side + r * 0.5
        tab = union(CS.circle(ring, 128).translate((cx, cy)),
                    CS.square((ring + r * 0.5 + wall, 2 * ring)).translate((cx if where == "left" else side - wall, cy - ring)))
    else:
        cx = (b[0] + b[2]) / 2
        strip = shape ^ CS.square((2 * ring, b[3] - b[1] + 2)).translate((cx - ring, b[1] - 1))
        edge = strip.bounds()[3] if not strip.is_empty() else b[3]
        cy = edge + r * 0.5
        tab = union(CS.circle(ring, 128).translate((cx, cy)), CS.square((2 * ring, cy - edge + 2 * wall)).translate((cx - ring, edge - 2 * wall)))
    soft = min(2.0, ring * 0.6)                              # a smooth fillet where the loop meets the shape
    joined_ = union(shape, tab).offset(soft, manifold3d.JoinType.Round, circular_segments=120).offset(-soft, manifold3d.JoinType.Round, circular_segments=120)
    return joined_.simplify(0.01) - CS.circle(r, 96).translate((cx, cy))


# little pictures to put beside a name: simple shapes of our own, each about 1 unit tall
def _bow():
    """A ribbon bow: two rounded loops either side of a knot, with two tails hanging down."""
    def soft(cs, r):
        return cs.offset(-r, manifold3d.JoinType.Round).offset(r, manifold3d.JoinType.Round, circular_segments=32)
    outer = soft(poly([(-0.06, 0.06), (-0.5, 0.42), (-0.66, 0.3), (-0.66, -0.18), (-0.5, -0.28), (-0.06, -0.06)]), 0.12)
    inner = soft(poly([(-0.2, 0.05), (-0.48, 0.26), (-0.55, 0.18), (-0.55, -0.1), (-0.48, -0.15), (-0.2, -0.04)]), 0.06)
    left = outer - inner
    knot = soft(CS.square((0.26, 0.3), True), 0.08)
    tail = soft(poly([(-0.04, -0.08), (-0.34, -0.66), (-0.2, -0.6), (-0.12, -0.7), (0.06, -0.12)]), 0.03)
    return union(left, left.mirror((1, 0)), knot, tail, tail.mirror((1, 0)))


def _paw():
    pad = CS.circle(0.5, 64).scale((0.62, 0.5)).translate((0, -0.18))
    toes = [CS.circle(0.5, 48).scale((0.22, 0.28)).translate((x, y)) for x, y in ((-0.36, 0.2), (-0.13, 0.4), (0.13, 0.4), (0.36, 0.2))]
    return union(pad, *toes)


def _crown():
    body = poly([(-0.5, -0.4), (0.5, -0.4), (0.5, 0.15), (0.28, -0.05), (0.0, 0.32), (-0.28, -0.05), (-0.5, 0.15)])
    gems = [CS.circle(0.08, 32).translate((x, y)) for x, y in ((-0.5, 0.2), (0.0, 0.38), (0.5, 0.2))]
    return union(body, *gems)


def _flower():
    petals = [CS.circle(0.2, 48).translate((0.26 * math.cos(a), 0.26 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    return union(*petals, CS.circle(0.16, 48))


def _snowflake():
    arms = []
    for k in range(6):
        a = k * 60
        arm = union(CS.square((0.09, 1.0), True).translate((0, 0.25)),
                    CS.square((0.07, 0.3), True).rotate(40).translate((0.07, 0.48)),
                    CS.square((0.07, 0.3), True).rotate(-40).translate((-0.07, 0.48)))
        arms.append(arm.rotate(a))
    return union(*arms, CS.circle(0.12, 32))


def _note():
    head = CS.circle(0.18, 48).scale((1.25, 1.0)).rotate(20).translate((-0.12, -0.32))
    stem = CS.square((0.07, 0.75)).translate((0.06, -0.32))
    flag = poly([(0.06, 0.43), (0.36, 0.2), (0.32, 0.05), (0.13, 0.23)])
    return union(head, stem, flag)


PICTURES = {"none": "None", "heart": "Heart", "star": "Star", "bow": "Bow", "paw": "Paw", "crown": "Crown", "flower": "Flower",
            "snowflake": "Snowflake", "note": "Music note"}


def picture(kind, height):
    """One of the little pictures, `height` mm tall, centred on (0, 0)."""
    shapes = {"heart": lambda: heart(1.0, 0.9), "star": lambda: star(1.0, 1.0, 5, 0.48), "bow": _bow, "paw": _paw, "crown": _crown,
              "flower": _flower, "snowflake": _snowflake, "note": _note}
    if kind not in shapes:
        return CS()
    cs = centred(shapes[kind]())
    _, h = size_of(cs)
    return cs.scale((height / h, height / h))


def with_picture(text, kind, where, letter_mm):
    """The words with a little picture after them (or before), tucked close so one outline goes round both."""
    if kind == "none" or text.is_empty():
        return text
    pic = picture(kind, letter_mm * 1.05)
    b, pb = text.bounds(), pic.bounds()
    gap = letter_mm * 0.08
    cy = (b[1] + b[3]) / 2 + letter_mm * 0.08
    x = b[2] + gap - pb[0] if where == "after" else b[0] - gap - pb[2]
    return centred(union(text, pic.translate((x, cy))))


# ----------------------------------------------------------------------------
# What a template makes
# ----------------------------------------------------------------------------
class Made:
    """What a template made: 3D solids (each on a filament) and/or laser layers, and anything worth saying."""

    def __init__(self):
        self.solids = []            # [(slot 1-8, Manifold, name)]
        self.laser = []             # [(role "cut"|"score"|"engrave", CrossSection)]
        self.notes = []
        self.warnings = []
        self.preview = None         # what to show, if not the solids themselves (the puzzle shows pieces sitting in the tray)
        self.home = None            # a picture of its own for the Home page (a lamp shown lit), instead of one drawn from the solids;
                                    # or something to call that makes it, if it takes a while to draw
        self.view = None            # the Home picture: "front" (standing, seen from the front), "top", a number in between
                                    # (0 = top, 1 = front), or None to go by its shape
        self.fine = 2               # the Home picture is drawn this many times bigger than asked, then made smaller: thin flat
                                    # things seen at an angle (a hanging mobile) want more, or their faces come out speckled
        self.plates = None          # files of their own: [{"id", "title", "objects": [{"name", "parts": [(slot, solid, name)]}]}]
        self.palette = None         # the colours a picture's filaments stand for, filament 1 first
        self.extra_files = []       # other files to write beside the usual ones: [(name, bytes, what it is)]
        self.lines = []             # laser lines that don't close up (from your own files): [(role, [(x, y), ...])]

    def add(self, slot, solid, name="part"):
        if solid is not None and not solid.is_empty():
            self.solids.append((int(slot), solid, name))

    def cut(self, cs, role="cut"):
        if cs is not None and not cs.is_empty():
            self.laser.append((role, cs))


def extrude(cs, height, z=0.0):
    if cs is None or cs.is_empty() or height <= 0:
        return manifold3d.Manifold()
    return cs.extrude(float(height)).translate((0.0, 0.0, float(z)))


SOFT_BASE, SOFT_LETTERS = 1.0, 0.7          # how far the top edges are rounded over, mm (0 = sharp)
EDGE = 1.0                                  # scales every rounded edge: 0 = sharp, 1 = fully soft


def soft_extrude(cs, height, z=0.0, soft=SOFT_BASE, steps=7, finish=True):
    """Like extrude, but the top edge is rounded over (a quarter round of `soft` mm), the way a moulded part looks.
    A stroke narrower than twice `soft` comes out gently domed. The sides stay straight, so it prints the same way.

    The surface is built directly from rings that follow the edge at set distances in from it, each ring at its own
    height, so the round is exactly even all the way along (no bumps where it meets the side)."""
    if cs is None or cs.is_empty() or height <= 0:
        return manifold3d.Manifold()
    H = float(height)
    r = min(float(soft) * (EDGE if finish else 1.0), H * 0.7)       # finish=False: a curve that is part of the design itself
    if r < 0.1:
        return extrude(cs, H, z)
    cs = cs.simplify(0.008)                             # letters arrive with thousands of points; this keeps the shape to 0.01 mm
    ang = np.linspace(0.0, math.pi / 2, steps + 1)
    inset = r * (1.0 - np.cos(ang))                     # how far in from the edge each ring is
    level = H - r + r * np.sin(ang)                     # and how high the surface is there
    rings = [[np.asarray(q, dtype=float) for q in cs.to_polygons()]]
    for d in inset[1:]:
        rings.append([np.asarray(q, dtype=float) for q in cs.offset(-float(d), manifold3d.JoinType.Round).to_polygons()])
    verts, tris, count = [], [], [0]

    def add(polys, zz):
        """Put a ring set's points in the list at one height; returns the number each ring's first point gets."""
        first = []
        for q in polys:
            first.append(count[0])
            verts.append(np.column_stack([q, np.full(len(q), zz)]))
            count[0] += len(q)
        return first

    def numbered(polys, first, backwards=False):
        if not polys:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([f + (np.arange(len(q))[::-1] if backwards else np.arange(len(q))) for q, f in zip(polys, first)])
    bottom = add(rings[0], 0.0)
    start = [add(rings[k], float(level[k])) for k in range(steps + 1)]
    # underneath (facing down) and the straight sides
    under = numbered(rings[0], bottom)
    tris.append(under[np.asarray(manifold3d.triangulate(rings[0]), dtype=np.int64)][:, ::-1])
    for q, fb, ft in zip(rings[0], bottom, start[0]):
        i = np.arange(len(q))
        j = (i + 1) % len(q)
        tris.append(np.column_stack([fb + i, fb + j, ft + j]))
        tris.append(np.column_stack([fb + i, ft + j, ft + i]))
    # the top: a sloping band between each ring and the next one in, then the flat middle
    for k in range(steps + 1):
        inner = rings[k + 1] if k < steps else []
        polys = rings[k] + [q[::-1] for q in inner]
        if not polys:
            break
        ids = np.concatenate([numbered(rings[k], start[k]), numbered(inner, start[k + 1] if k < steps else [], backwards=True)])
        tris.append(ids[np.asarray(manifold3d.triangulate(polys), dtype=np.int64)])
    verts, tris = np.vstack(verts), np.vstack(tris)
    # (full precision, so the top is exactly the height asked for and things standing on it touch it exactly)
    mesh = manifold3d.Mesh64(vert_properties=np.asarray(verts, dtype=np.float64), tri_verts=np.asarray(tris, dtype=np.uint64))
    solid = manifold3d.Manifold(mesh)
    if solid.is_empty() or solid.status() != manifold3d.Error.NoError or solid.volume() <= 0:
        return extrude(cs, H, z)                        # never let the finish break a design: fall back to a plain edge
    return solid.translate((0.0, 0.0, float(z)))


def soft_under(base_cs, *on_top, soft=SOFT_BASE):
    """How far a base's top edge can be rounded over while everything standing on it still stands on flat."""
    tops = [t for t in on_top if t is not None and not t.is_empty()]
    r = float(soft)
    while r > 0.15:
        flat = base_cs.offset(-(r + 0.15), manifold3d.JoinType.Round)
        if all((t - flat).is_empty() for t in tops):
            return r
        r -= 0.25
    return 0.0


def round_cutter(outline, top, soft=0.8):
    """What to take away to round over the top edges of `outline` at height `top`: the sliver between a sharp edge and a
    rounded one. Take it off every part that meets that edge (a body and the colours set into it) so they stay flush."""
    r = float(soft) * EDGE
    if r < 0.1 or outline is None or outline.is_empty():
        return manifold3d.Manifold()
    tall = r / 0.7 + 0.6
    rounded = soft_extrude(outline, tall, top - tall, soft)
    slab = extrude(outline.offset(0.05, manifold3d.JoinType.Round), r + 0.02, top - r - 0.01)
    return slab - rounded


def round_top(body, outline, top, soft=0.8):
    """Round over the top edges of a finished solid where its top follows `outline` (a flat shape; for a box, the rim:
    the outside minus the opening) at height `top`. Everything else about the solid is left alone."""
    if body.is_empty():
        return body
    cut = round_cutter(outline, top, soft)
    return body if cut.is_empty() else body - cut


def round_top_auto(body, soft=0.8):
    """Round over whatever edges a finished solid has at its very top (its flat top face, whatever shape that is)."""
    if body.is_empty():
        return body
    top = body.bounding_box()[5]
    return round_top(body, body.slice(top - 0.02), top, soft)


def soft_letters(cs, height, z=0.0):
    """Letters (or any raised decoration) with their top edges rounded over."""
    return soft_extrude(cs, height, z, SOFT_LETTERS)


def raised(made, base_cs, top_cs, base_t, top_t, base_slot, top_slot, sink=0.0):
    """The usual two-colour piece: a base, with letters standing up on top of it in another colour. Top edges are
    rounded over; the base's round stops short of the letters so they always stand on flat."""
    if not sink and not base_cs.is_empty() and not top_cs.is_empty():
        made.add(base_slot, soft_extrude(base_cs, base_t, 0.0, soft_under(base_cs, top_cs)), "base")
        made.add(top_slot, soft_letters(top_cs, top_t, base_t), "letters")
        return
    made.add(base_slot, extrude(base_cs, base_t), "base")
    made.add(top_slot, extrude(top_cs, top_t + sink, base_t - sink) - extrude(base_cs, base_t) if sink else extrude(top_cs, top_t, base_t), "letters")


# ----------------------------------------------------------------------------
# Field kinds the page understands
# ----------------------------------------------------------------------------
def F(key, label, kind, default, **more):
    return {"key": key, "label": label, "kind": kind, "default": default, **more}


TEXT = lambda default="Lilly", label="Words", lines=False: F("text", label, "lines" if lines else "text", default)      # noqa: E731
FONT = lambda default="Arial Black": F("font", "Font", "font", default)                                                  # noqa: E731
MM = lambda key, label, default, lo, hi, step=0.5, **m: F(key, label, "mm", default, min=lo, max=hi, step=step, **m)     # noqa: E731
CHOICE = lambda key, label, default, options: F(key, label, "choice", default, options=options)                          # noqa: E731
CHECK = lambda key, label, default: F(key, label, "check", default)                                                      # noqa: E731
SLOT = lambda key, label, default: F(key, label, "slot", default, only="3d")                                             # noqa: E731


def LAYOUT(default="first"):
    """How two or more lines are set: one big and the rest small and neat, or all the same."""
    return F("layout", "With two lines or more", "choice", default, options=LAYOUTS)


def only(field, output):
    return {**field, "only": output}


def when(field, **shown_for):
    """Show a setting only while other settings have one of these values, e.g. when(size, size_by=["height"])."""
    return {**field, "when": {k: [str(x) for x in v] for k, v in shown_for.items()}}


# ----------------------------------------------------------------------------
# The templates (Batch 1: names and text)
# ----------------------------------------------------------------------------
def name_sign(s, output):
    made = Made()
    text = stacked(s["text"], s["font"], s["letter_mm"], s["letter_mm"] * 0.12, spacing=s["spacing"] / 100)
    if text.is_empty():
        made.warnings.append("Type some words first.")
        return made
    text = curved(with_picture(bolder(text, s["weight"]), s["picture"], "after", s["letter_mm"]), s["curve"])
    base = blob(text, s["border"], straight=not s["curve"]) if s["backing"] == "outline" else backing(s["backing"], text, s["border"])
    if not base.is_empty():
        base = with_loop(base, "top", s["hole_mm"]) if s["hole"] == "top" else hole_at(base, s["hole"], s["hole_mm"], 2.5)
    if output == "3d":
        if base.is_empty():
            made.add(s["letter_slot"], soft_extrude(text, s["letters_t"]), "letters")
        else:
            raised(made, base, text, s["base_t"], s["letters_t"], s["base_slot"], s["letter_slot"])
    else:
        if base.is_empty():
            made.cut(text)
        else:
            made.cut(base)
            if s["letters"] == "engrave":
                made.cut(text, "engrave")
            elif s["letters"] == "score":
                made.cut(text, "score")
            else:                                        # cut out separately, to glue on: placed beside the base
                bw, _ = size_of(base)
                made.cut(text.translate((bw + 5, 0)))
                made.notes.append("The letters are cut as a separate piece beside the sign, to glue on top.")
    return made


def script_name(s, output):
    """A joined-up name cut out as one piece, plain or on a smooth outline in a second colour (a layered look)."""
    made = Made()
    if s["outline"]:                                     # the outline behind holds every letter: no bar, no squeezing needed
        cs, words = stacked(s["text"], s["font"], s["letter_mm"], s["letter_mm"] * 0.12), []
    else:
        cs, words = text2d.joined(s["text"], s["font"], s["letter_mm"], dots=s["dots"], bar=s["bar"])
    if cs.is_empty():
        made.warnings.append("Type a name first.")
        return made
    cs = curved(with_picture(bolder(cs, s["weight"]), s["picture"], "after", s["letter_mm"]), s["curve"])
    made.notes += words
    if s["outline"]:
        base = blob(cs, s["border"])
        if output == "3d":
            raised(made, base, cs, s["base_t"], s["thick"], s["base_slot"], s["slot"])
        else:
            made.cut(base)
            made.cut(cs.translate((size_of(base)[0] / 2 + size_of(cs)[0] / 2 + 6, 0)))
            made.notes.append("Two layers: the outline, and the name to glue on top. Two colours of acrylic or wood look lovely.")
    elif output == "3d":
        made.add(s["slot"], soft_extrude(cs, s["thick"]), "name")
    else:
        made.cut(cs)
    return made


def keychain(s, output):
    """A name keychain the way the good ones look: chunky letters set close, a thick smooth outline in a second colour,
    and a ring loop blended into it. Letters can be fattened, the name curved, and a little picture added."""
    made = Made()
    text = text2d.text_shape(s["text"], s["font"], s["letter_mm"], spacing=s["spacing"] / 100)
    if text.is_empty():
        made.warnings.append("Type a name first.")
        return made
    text = with_picture(bolder(text, s["weight"]), s["picture"], s["picture_at"], s["letter_mm"])
    text = curved(text, s["curve"])
    if s["style"] == "outline":
        base = blob(text, s["border"], s["smooth"], straight=not s["curve"])
    else:
        tw, th = size_of(text)
        base = rounded_rect(tw + 2 * s["border"], th + 2 * s["border"], (th + 2 * s["border"]) * 0.35)
    base = with_loop(base, s["loop"], s["hole_mm"])
    if output == "3d":
        raised(made, base, text, s["base_t"], s["letters_t"], s["base_slot"], s["letter_slot"])
    else:
        made.cut(base)
        if s["letters"] == "layer":
            bw, _ = size_of(base)
            made.cut(text.translate((bw / 2 + size_of(text)[0] / 2 + 6, 0)))
            made.notes.append("Two layers: the outline piece, and the letters cut separately to glue on top (try two colours of acrylic or wood).")
        else:
            made.cut(text, "engrave" if s["letters"] == "engrave" else "score")
    return made


def big_letter(s, output):
    """A big initial with the name across it (STL Buddy's "Name Maker" idea): two pieces that fit together."""
    made = Made()
    initial = (s["initial"] or "A").strip()[:1] or "A"
    letter = bolder(text2d.text_shape(initial, s["letter_font"], s["size"]), s["weight"])
    name, words = text2d.joined(s["text"], s["name_font"], s["size"] * s["name_scale"] / 100, dots="join", bar="auto")
    if letter.is_empty() or name.is_empty():
        made.warnings.append("Type an initial and a name.")
        return made
    name = name.translate((0, s["size"] * s["name_lift"] / 100))
    whole = union(letter, blob(name, s["name_border"]))
    made.notes += words
    if output == "3d":
        made.add(s["letter_slot"], soft_extrude(whole, s["base_t"], 0.0, soft_under(whole, name)), "letter")
        made.add(s["name_slot"], soft_letters(name, s["name_t"], s["base_t"]), "name")
    else:
        made.cut(whole)
        bw, _ = size_of(whole)
        made.cut(name.translate((bw * 0.5 + size_of(name)[0] / 2 + 8, 0)))
        made.notes.append("Two layers: the letter, and the name cut separately to glue across it.")
    return made


def balloon_letters(s, output):
    """Puffy balloon letters: flat on the bed, rounded on top."""
    from scipy import ndimage

    from . import repair
    made = Made()
    text = text2d.text_shape(s["text"], s["font"], s["letter_mm"], spacing=s["spacing"] / 100)
    if text.is_empty():
        made.warnings.append("Type some letters first.")
        return made
    pitch = max(0.15, s["letter_mm"] / 180)
    puff = s["letter_mm"] * s["puff"] / 100
    b = text.bounds()
    pad = 3
    nx, ny = int((b[2] - b[0]) / pitch) + 2 * pad, int((b[3] - b[1]) / pitch) + 2 * pad
    xs = b[0] + (np.arange(nx) - pad + 0.5) * pitch
    ys = b[1] + (np.arange(ny) - pad + 0.5) * pitch
    inside = _raster(text, xs, ys)
    depth = ndimage.distance_transform_edt(inside) * pitch                    # how far inside the letter each spot is
    r = max(pitch * 2, min(puff, depth.max()))
    height = np.where(inside, s["base_t"] + r * np.sqrt(np.clip(1 - (1 - np.minimum(depth, r) / r) ** 2, 0, 1)), 0.0)
    from skimage import measure
    zp = pitch / 2
    nz = int(height.max() / zp) + 4
    zs = (np.arange(nz) - 1) * zp
    # inside the letters wherever the spot is below the puffy top and above the bed: a smooth field, so a smooth skin
    field = np.minimum(height.T[:, :, None] - zs[None, None, :], zs[None, None, :] + 1e-6)
    field = np.pad(field, 1, constant_values=-1.0)
    v, f, _, _ = measure.marching_cubes(field, level=0.0, spacing=(pitch, pitch, zp))
    v = v + np.array([xs[0] - pitch, ys[0] - pitch, zs[0] - zp])
    import trimesh
    mesh = trimesh.Trimesh(v, np.asarray(f)[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    v = np.asarray(mesh.vertices)
    v[:, 2] = np.maximum(v[:, 2] - max(0.0, v[:, 2].min()), 0.0)
    solid = repair.to_manifold(v, np.asarray(mesh.faces))
    if solid.is_empty():
        made.warnings.append("The letters didn't come out as a sealed solid. Try a bolder font or a bigger size.")
    made.add(s["slot"], solid, "balloon letters")
    return made


def _raster(cs, xs, ys):
    """Which grid spots (ys x xs) are inside a flat shape. Each outline is filled and flipped in turn (even-odd),
    which is right for a clean shape whose holes sit inside its outlines."""
    from PIL import Image, ImageDraw
    nx, ny = len(xs), len(ys)
    pitch = xs[1] - xs[0]
    result = np.zeros((ny, nx), dtype=bool)
    for poly in cs.to_polygons():
        poly = np.asarray(poly)
        if len(poly) < 3:
            continue
        img = Image.new("1", (nx, ny), 0)
        pts = [((x - xs[0]) / pitch, (y - ys[0]) / pitch) for x, y in poly]
        ImageDraw.Draw(img).polygon(pts, fill=1)
        result ^= np.asarray(img, dtype=bool)
    return result


def cake_topper(s, output):
    """Words on one or two stakes. Plain, or layered: the words on a smooth outline in a second colour (glitter card, mirror acrylic)."""
    made = Made()
    if s["layered"]:                                      # the back piece holds every letter: no bar under the words
        name, words = stacked(s["text"], s["font"], 20.0, 20.0 * 0.12), []
    else:
        name, words = text2d.joined(s["text"], s["font"], 20.0, dots="join", bar="always")
    if name.is_empty():
        made.warnings.append("Type the words first.")
        return made
    w, _ = size_of(name)
    k = s["width"] / w
    name = curved(bolder(name.scale((k, k)), s["weight"]), s["curve"])
    back = blob(name, s["border"]) if s["layered"] else name
    b = back.bounds()
    stake_w = max(4.0, s["width"] * 0.04)
    stakes = []
    spots = [(b[0] + b[2]) / 2] if int(s["stakes"]) == 1 else [b[0] + (b[2] - b[0]) * 0.25, b[0] + (b[2] - b[0]) * 0.75]
    for x in spots:
        strip = back ^ CS.square((stake_w, b[3] - b[1] + 2)).translate((x - stake_w / 2, b[1] - 1))
        top = (strip.bounds()[1] if not strip.is_empty() else b[1]) + stake_w        # up into the bottom edge right above it
        pts = [(x - stake_w / 2, top), (x + stake_w / 2, top), (x + stake_w / 2, b[1] - s["stake_mm"] + stake_w),
               (x, b[1] - s["stake_mm"]), (x - stake_w / 2, b[1] - s["stake_mm"] + stake_w)]
        stakes.append(poly(pts))
    topper = union(back, *stakes)
    made.notes += [w_ for w_ in words if "bar" not in w_]
    if output == "3d":
        if s["layered"]:
            raised(made, topper, name, s["thick"], s["top_t"], s["base_slot"], s["slot"])
        else:
            made.add(s["slot"], soft_extrude(topper, s["thick"], 0.0, SOFT_LETTERS), "topper")
        made.notes.append("Print it lying flat. Food-safe filament and a sealed finish are your choice to make; this tool doesn't check them.")
    else:
        made.cut(topper)
        if s["layered"]:
            made.cut(name.translate((size_of(topper)[0] / 2 + size_of(name)[0] / 2 + 8, 0)))
            made.notes.append("Two layers: the back piece with its stakes, and the words to glue on top.")
    return made


def plate_frame(w, h, corner, style):
    """A thin line round a plate's words. w, h: the frame's own outside size."""
    line = 1.2
    if style == "plaque":                                # corners scooped out, like an engraved plaque
        scoop = min(h * 0.16, w * 0.1)
        def scooped(ww, hh, r):
            cs = CS.square((ww, hh), True)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    cs = cs - circle(2 * r).translate((sx * ww / 2, sy * hh / 2))
            return cs
        return scooped(w, h, scoop) - scooped(w - 2 * line, h - 2 * line, scoop + line * 0.42)
    if style == "bold":                                  # a chunky rounded frame (2.5 mm), the printed plate's own look
        line = 2.5
    r = max(1.0, corner)
    one = rounded_rect(w, h, r) - rounded_rect(w - 2 * line, h - 2 * line, max(0.5, r - line))
    if style == "double":                                # a second, finer line just inside
        gap, fine = 1.5, 0.7
        w2, h2, r2 = w - 2 * (line + gap), h - 2 * (line + gap), max(0.5, r - line - gap)
        one = union(one, rounded_rect(w2, h2, r2) - rounded_rect(w2 - 2 * fine, h2 - 2 * fine, max(0.3, r2 - fine)))
    return one


def picture_beside(text, kind, letter_mm):
    """The words and a little picture after them, as two shapes (so the picture can be its own colour), centred together."""
    if kind == "none" or text.is_empty():
        return centred(text), CS()
    pic = picture(kind, letter_mm * 1.05)
    b, pb = text.bounds(), pic.bounds()
    gap = letter_mm * 0.18
    cy = (b[1] + b[3]) / 2 + letter_mm * 0.04
    pic = pic.translate((b[2] + gap - pb[0], cy))
    both = union(text, pic).bounds()
    shift = (-(both[0] + both[2]) / 2, -(both[1] + both[3]) / 2)
    return text.translate(shift), pic.translate(shift)


PLATE_T = 4.0            # the printed plate's thickness (it prints flat, face up)


def name_plate(s, output):
    made = Made()
    text = lockup(s["text"], s["font"], s["letter_mm"], s["layout"])
    if output == "3d":
        text = sturdy(text)                              # an elegant font's hairlines made wide enough to print
    if text.is_empty():
        made.warnings.append("Type the name first.")
        return made
    if output == "laser":
        text = centred(with_picture(text, s["picture"], "after", s["letter_mm"]))
        pic = CS()
    else:
        text, pic = picture_beside(text, s["picture"], s["letter_mm"])
    tw, th = size_of(union(text, pic))
    w, h = max(s["width"], tw + 2 * s["border"]), max(s["height"], th + 2 * s["border"])
    frame = CS()
    if s["frame"]:                                       # a frame round the name, inset from the plate's edge
        inset = min(4.0, s["border"] * 0.45)
        style = s["frame_style"] if output == "laser" or s["frame_style"] != "plaque" else "bold"
        frame = plate_frame(w - 2 * inset, h - 2 * inset, s["corner"] - inset, style)
    if output == "3d":
        from . import calibrate
        T, lt = max(3.0, min(s["thick"], 8.0)), s["letters_t"]
        corner = max(1.0, min(s["corner"], h / 2 - 0.5, w / 2 - 0.5))
        outline = rounded_rect(w, h, corner)
        plate = soft_extrude(outline, T, 0.0, 1.2)
        plate = plate ^ manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(       # a 0.4 mm chamfer round the back edge
            [outline.offset(-0.4, manifold3d.JoinType.Round).extrude(0.01), outline.extrude(T - 0.4).translate((0, 0, 0.4))],
            manifold3d.OpType.Add))
        hang = s.get("hang", "stand")
        if hang in ("keyhole", "both"):                  # two keyholes in the back for screws (the heads slide in behind lips)
            for sx in (-1, 1):
                cx = sx * w * 0.3
                lips = union(circle(8.5).translate((cx, -2.5)), CS.square((4.4, 9.0)).translate((cx - 2.2, -2.5)))
                behind = union(circle(8.5).translate((cx, -2.5)), rounded_rect(8.5, 13.0, 4.25).translate((cx, 2.0)))
                plate = plate - extrude(lips, 1.21, -0.01) - extrude(behind, min(1.5, T - 2.4), 1.2)
            made.notes.append("Two keyholes in the back: put two screws in the door about "
                              f"{w * 0.6:.0f} mm apart, leave the heads out 3 mm, and slide the plate down over them.")
        made.add(s["base_slot"], plate, "plate")
        made.add(s["letter_slot"], soft_extrude(text, lt + 0.01, T - 0.01, 0.45), "name")
        if not frame.is_empty():
            made.add(s["letter_slot"], soft_extrude(frame, lt + 0.01, T - 0.01, 0.4), "frame")
        if not pic.is_empty():
            made.add(s.get("picture_slot", 3), soft_extrude(pic, lt + 0.01, T - 0.01, 0.45), "picture")
        if hang in ("stand", "both"):
            # a foot with a slot leaning back: the plate's bottom edge drops in and it stands at the lean you pick
            fit = float(calibrate.current()["fit"])
            lean = math.radians(max(0.0, min(s["lean"], 30.0)))
            fl, fd, fh = min(w * 0.62, 130.0), max(30.0, T * 6.0), 14.0
            foot_plan = rounded_rect(fl, fd, 8.0)
            foot = soft_extrude(foot_plan, fh, 0.0, 2.0) ^ manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(
                [foot_plan.offset(-0.4, manifold3d.JoinType.Round).extrude(0.01), foot_plan.extrude(fh - 0.4).translate((0, 0, 0.4))],
                manifold3d.OpType.Add))
            gap = T + 2 * fit
            sy = -fd / 2 + 5.0 + gap / 2                  # the slot near the front: a low lip in front, the weight behind
            tilt = lambda m: m.rotate((-math.degrees(lean), 0, 0)).translate((0, sy, 3.0))          # noqa: E731 - slot's frame
            slot = tilt(manifold3d.Manifold.cube((fl + 2, gap, fh * 2), True).translate((0, 0, fh)))
            lip = 6.0                                     # in front of the plate the stand is only this tall, so the frame shows
            front = tilt(manifold3d.Manifold.cube((fl + 2, 100.0, fh * 3)).translate((-(fl + 2) / 2, -100.0 - gap / 2, -fh)))
            front = front ^ manifold3d.Manifold.cube((fl + 4, fd + 4, fh)).translate((-(fl + 4) / 2, -(fd + 4) / 2, lip))
            foot = foot - slot - front
            fx = 0.0
            fy = -(h / 2 + fd / 2 + 10.0)
            made.add(s["base_slot"], foot.translate((fx, fy, 0)), "stand")
            # the picture: the plate standing in its stand
            stood = []
            def stand_up(sol):
                m = sol.rotate((90, 0, 0)).translate((0, T / 2, h / 2))      # face to the front, bottom edge centred on the origin
                return m.rotate((-math.degrees(lean), 0, 0)).translate((0, sy, 3.0))     # leaning back, down in the slot
            for slot_, sol, name in made.solids:
                stood.append((slot_, foot if name == "stand" else stand_up(sol), name))
            made.preview = stood
            made.view = "front"
            made.notes.append(f"Print the plate flat, face up (the name and frame are a colour change at {T:g} mm), and the stand "
                              f"on its bottom. The plate's bottom edge drops into the stand's slot and leans back {math.degrees(lean):.0f} degrees.")
        else:
            made.view = 0.4
            made.notes.append(f"Print it flat, face up: the name and frame are a colour change at {T:g} mm.")
    else:
        mat = s["material"]
        plate = rounded_rect(w, h, s["corner"])
        made.cut(plate)
        made.cut(centred(text), "engrave")
        if not frame.is_empty():
            made.cut(frame, "engrave")
        # a foot that holds the plate up: a long rounded block with a slot the plate's bottom edge pushes into
        foot_w, foot_h = min(w * 0.7, 120.0), max(14.0, h * 0.3)
        foot = rounded_rect(foot_w, foot_h, 3) - CS.square((foot_w * 0.6, mat + 0.1), True).translate((0, foot_h * 0.1))
        made.cut(foot.translate((0, -h / 2 - foot_h / 2 - 6)))
        made.notes.append(f"Cut the plate and the foot from {mat:g} mm material. Push the plate's bottom edge into the foot's slot; "
                          "a dab of glue holds it.")
    return made


def text_maker(s, output):
    made = Made()
    text = text2d.text_shape(s["text"], s["font"], s["letter_mm"], spacing=s["spacing"] / 100, align=s["align"])
    if text.is_empty():
        made.warnings.append("Type some words first.")
        return made
    text = curved(bolder(text, s["weight"]), s["curve"])
    if output == "3d":
        if s["plate"]:
            base = text.offset(s["border"], manifold3d.JoinType.Round, circular_segments=32)
            base = base.offset(s["border"] * 2, manifold3d.JoinType.Round).offset(-s["border"] * 2, manifold3d.JoinType.Round)
            raised(made, base, text, s["base_t"], s["letters_t"], s["base_slot"], s["letter_slot"])
        else:
            made.add(s["letter_slot"], soft_extrude(text, s["letters_t"]), "words")
            if len(text2d.islands(text)) > 1:
                made.notes.append("Without a back plate each letter prints as its own piece.")
    else:
        if s["laser"] == "cut":
            made.cut(text)
        else:
            plate = backing(s["laser_plate"], text, s["border"] * 2 + 2) if s["laser_plate"] != "none" else CS()
            if not plate.is_empty():
                made.cut(plate)
            else:
                made.notes.append("Engraving only, with nothing cut: put the item you're engraving under the laser.")
            made.cut(text, "engrave")
    return made


def pillow(size, height, r, round_plan=False):
    """A bead body: straight-ish sides with rounded corners, a softly domed top and a flat bottom with a 0.4 mm chamfer (it
    prints standing on its flat bottom with nothing hanging)."""
    plan = rounded_rect(size, size, size / 2 if round_plan else r)
    r = min(r, height * 0.45, size * 0.3)
    top = plan.offset(-r, manifold3d.JoinType.Round)
    parts = [plan.offset(-0.4, manifold3d.JoinType.Round).extrude(0.01), plan.extrude(height - r - 0.4).translate((0, 0, 0.4))]
    for k in range(1, 6):                               # the dome: rings in towards the middle as it rises
        a = math.pi / 2 * k / 5
        parts.append(plan.offset(-r * (1 - math.cos(a)), manifold3d.JoinType.Round).extrude(0.01)
                     .translate((0, 0, height - r + r * math.sin(a) - 0.01)))
    del top
    return manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(parts, manifold3d.OpType.Add))


def teardrop(d, length):
    """A hole along x that prints without sagging: round below, coming to a 45 degree point on top."""
    r = d / 2
    tip = r * math.sqrt(2)
    cs = union(circle(d), poly([(-r * math.sqrt(0.5), r * math.sqrt(0.5)), (0.0, tip), (r * math.sqrt(0.5), r * math.sqrt(0.5))]))
    return cs.extrude(length).translate((0, 0, -length / 2)).rotate((90, 0, 0)).rotate((0, 0, 90))   # (along x, point up)


BEAD_COLOURS = (1, 5, 6, 8)      # a mixed set: four body colours from the tool's colour set


def letter_beads(s, output):
    """Letter beads or tiles: one per letter, the letter raised on top. Beads have a cord hole and a tray to keep them in."""
    made = Made()
    letters = [ch for ch in str(s["text"]) if not ch.isspace()][:40]
    if not letters:
        made.warnings.append("Type some letters first.")
        return made
    size = s["size"]
    bead = s["kind"] == "bead"
    gap = 4.0
    mixed = s.get("colours", "mixed") == "mixed"
    H = max(s["thick"], 0.0) if not bead else max(s["thick"], s["hole_mm"] + 3.2)
    for i, ch in enumerate(letters):
        x = i * (size + gap)
        glyph = centred(text2d.text_shape(ch, s["font"], size * 0.58))
        if output == "3d":
            glyph = sturdy(glyph, 0.8)
            body = pillow(size, H, min(3.0, size * 0.22), s["shape"] == "round")
            if bead:                                     # the cord hole: across, a teardrop so its top prints without sagging
                hole = teardrop(s["hole_mm"], size + 2).translate((0, 0, H / 2 - 0.2))
                body = body - hole
            slot = BEAD_COLOURS[i % len(BEAD_COLOURS)] if mixed and s["tile_slot"] == 1 else s["tile_slot"]
            made.add(slot, body.translate((x, 0, 0)), f"tile {ch}")
            made.add(s["letter_slot"], soft_extrude(glyph, 0.8, H - 0.01, 0.35).translate((x, 0, 0)), f"letter {ch}")
        else:
            tile = rounded_rect(size, size, size * (0.5 if s["shape"] == "round" else 0.15)).translate((x, 0))
            made.cut(tile)
            made.cut(glyph.translate((x, 0)), "engrave")
    if output == "3d" and bead and s.get("tray", True):
        # a tray with a pocket for every bead (0.4 mm spare all round), to keep the set together
        n = len(letters)
        cols = min(n, 6)
        rows = (n + cols - 1) // cols
        pocket, wall, floor = size + 0.8, 2.4, 1.6
        tw, td = cols * pocket + (cols + 1) * wall, rows * pocket + (rows + 1) * wall
        plan = rounded_rect(tw, td, 5.0)
        depth = floor + H * 0.55
        tray = soft_extrude(plan, depth, 0.0, 1.2) ^ manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(
            [plan.offset(-0.4, manifold3d.JoinType.Round).extrude(0.01), plan.extrude(depth - 0.4).translate((0, 0, 0.4))],
            manifold3d.OpType.Add))
        for k in range(n):
            cx = -tw / 2 + wall + pocket / 2 + (k % cols) * (pocket + wall)
            cy = td / 2 - wall - pocket / 2 - (k // cols) * (pocket + wall)
            tray = tray - extrude(rounded_rect(pocket, pocket, min(3.4, pocket * 0.25)), depth, floor).translate((cx, cy, 0))
        ty = -(size / 2 + gap + td / 2 + 4)
        made.add(s.get("tray_slot", 1), tray.translate(((n - 1) * (size + gap) / 2, ty, 0)), "tray")
        made.notes.append("The tray keeps the set together: each bead sits in its own pocket.")
    if output == "3d":
        made.view = 0.45
        if bead:
            made.notes.append(f"Each bead prints standing on its flat bottom, letter up, with a {s['hole_mm']:g} mm cord hole across "
                              "(pointed on top so it prints clean). Elastic cord of 1 mm suits a 2.5 to 3 mm hole.")
        made.notes.append(f"The letters are filament {s['letter_slot']}: a colour change near the top of the beads.")
    if s["kind"] == "bead" and output == "laser":
        made.notes.append("Laser tiles are flat: string beads are 3D printed only.")
    return made


STAMP_USES = {"clay": ("Clay, soap or wax", 1.4), "dough": ("Play dough or cookies", 2.5), "ink": ("Ink on paper", 1.2)}


def stamp(s, output):
    """A one-piece stamp: a fluted handle that flares at 45 degrees into the block, the words raised on the block's face.
    It prints standing on the handle's top, so the face is on top and comes out crisp, with nothing to glue."""
    made = Made()
    text = text2d.text_shape(s["text"], s["font"], s["letter_mm"])
    if text.is_empty():
        made.warnings.append("Type the words first.")
        return made
    text = sturdy(text, 0.9)                              # strokes at least 0.9 mm, so they don't snap or smudge
    face = text.mirror((1, 0))                            # a stamp prints back to front
    tw, th = size_of(face)
    w, h = tw + 2 * s["border"], th + 2 * s["border"]
    pad = rounded_rect(w, h, min(4.0, h / 2 - 0.1)) if s["frame"] != "oval" else oval(w * 1.15, h * 1.3)
    if s["frame"] != "none":
        face = union(face, pad - pad.offset(-1.4, manifold3d.JoinType.Round))
    relief = s["relief"]
    # the handle: a fluted grip shaped like the block (round under short words, a rounded bar under long ones)
    hd = min(h, max(16.0, h * 0.8))
    hw = min(max(hd, w * 0.55), 60.0)
    R, Hh = hd / 2, 26.0
    grip = rounded_rect(hw, hd, R - 0.01)
    handle = manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(
        [grip.offset(-0.4, manifold3d.JoinType.Round).extrude(0.01), grip.extrude(Hh - 0.4).translate((0, 0, 0.4))],
        manifold3d.OpType.Add))
    ring = np.asarray(max(grip.to_polygons(), key=len), dtype=float)
    seg = np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    total = along[-1]
    flutes = int(max(8, total // 5.0))
    grooves = []
    for k in range(flutes):                               # grooves spaced evenly round the grip, for a sure hold
        d = total * k / flutes
        i = int(np.searchsorted(along, d, side="right") - 1) % len(ring)
        a0, a1 = ring[i], ring[(i + 1) % len(ring)]
        tng = (a1 - a0) / max(np.linalg.norm(a1 - a0), 1e-9)
        pt = a0 + tng * (d - along[i])
        nrm = np.array([tng[1], -tng[0]])
        if np.dot(nrm, pt) < 0:
            nrm = -nrm
        c = pt + nrm * 0.55
        grooves.append(manifold3d.Manifold.cylinder(Hh - 7.0, 1.3, 1.3, 20).translate((float(c[0]), float(c[1]), 3.0)))
    handle = handle - manifold3d.Manifold.batch_boolean(grooves, manifold3d.OpType.Add)
    # the shoulder: from the grip out to the block's outline at 45 degrees or steeper (nothing hangs in the air)
    half = max(0.0, (hw - hd) / 2)
    def from_grip(q):
        x = min(max(q[0], -half), half)
        return math.hypot(q[0] - x, q[1]) - R
    reach = max(from_grip(q) for ring_ in pad.to_polygons() for q in ring_)
    flare = max(3.0, reach + 1.0)
    shoulder = manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(
        [grip.extrude(0.01).translate((0, 0, Hh - 0.01)), pad.extrude(0.01).translate((0, 0, Hh + flare - 0.01))],
        manifold3d.OpType.Add))
    knob_d = hd
    block_t = 6.0
    z_face = Hh + flare + block_t
    block = pad.extrude(block_t).translate((0, 0, Hh + flare))
    body = handle + shoulder + block
    if s.get("top_words", True):                          # the words on top of the handle (shallow), so you know which way is up
        first = str(s["text"]).split("\n")[0].strip()
        top = text2d.text_shape(first, s["font"], 6.0) if first else CS()
        if not top.is_empty():
            k = min(1.0, (knob_d * 0.66) / max(size_of(top)[0], 1e-6))
            top = centred(sturdy(top.scale((k, k)), 0.8)).mirror((0, 1))   # read from above when you hold it
            body = body - extrude(top, 0.61, -0.01)
    made.add(1, body, "stamp")
    # the face: each letter with a slightly wider foot, so the edges are strong and clay lets go cleanly
    foot = face.offset(0.25, manifold3d.JoinType.Round)
    letters = extrude(foot, relief * 0.45 + 0.01, z_face - 0.01) + extrude(face, relief + 0.01, z_face - 0.01)
    made.add(s.get("face_slot", 2), letters, "raised words")
    # the picture also shows what it makes: the words pressed into a disc of clay, the right way round (not printed)
    slab_plan = rounded_rect(w + 10.0, h + 10.0, min(8.0, (h + 10.0) / 2 - 0.1))
    disc = soft_extrude(slab_plan, 4.0, 0.0, 1.5)
    disc = disc - extrude(text.offset(0.15, manifold3d.JoinType.Round), relief + 0.01, 4.0 - relief)
    if s["frame"] != "none":
        disc = disc - extrude(pad - pad.offset(-1.4, manifold3d.JoinType.Round), relief + 0.01, 4.0 - relief)
    made.preview = list(made.solids) + [(5, disc.translate((0, -(h + 18.0), 0)), "what it stamps (not printed)")]
    made.view = 0.55
    use, depth = STAMP_USES.get(s.get("use", "clay"), STAMP_USES["clay"])
    made.notes.append("It prints in one piece standing on the top of its handle, with the words facing up, back to front, so "
                      "they stamp the right way round. Nothing to glue.")
    made.notes.append(f"The face is filament {s.get('face_slot', 2)}: a colour change at {z_face:.1f} mm, only for looks.")
    if s.get("use") == "ink":
        made.notes.append("For ink on paper, print it in a soft filament (TPU) so it presses evenly, or glue a thin foam pad behind "
                          "a printed face.")
    elif s.get("use") == "dough":
        made.notes.append("For dough and cookies, press it in gently and lift straight up; a dusting of flour stops sticking.")
    else:
        made.notes.append("For clay, soap or wax, press it in and lift straight up; a little cornflour (clay) or oil (soap moulds) helps it let go.")
    if abs(relief - depth) > 0.6:
        made.notes.append(f"For {use.lower()} a raised depth of about {depth:g} mm works best (yours is {relief:g} mm).")
    return made


def drink_markers(s, output):
    made = Made()
    names = [n.strip() for n in str(s["text"]).split("\n") if n.strip()][:12]
    if not names:
        made.warnings.append("Type one name per line.")
        return made
    x = 0.0
    for n in names:
        cs, _ = text2d.joined(n, s["font"], s["letter_mm"], dots="join", bar="always")
        cs = centred(cs)
        w, h = size_of(cs)
        ring_r = s["stem_mm"] / 2 + 0.3
        wall = 1.6
        ring = CS.circle(ring_r + wall, 64) - CS.circle(ring_r, 64)
        gap = CS.square((s["stem_mm"] * 0.8, ring_r + wall + 1)).translate((-s["stem_mm"] * 0.4, -ring_r - wall - 1))
        ring = (ring - gap).translate((0, -h / 2 - ring_r - wall + 0.8))
        piece = union(cs, ring).translate((x + w / 2, 0))
        made.add(s["slot"], soft_extrude(piece, s["thick"], 0.0, 0.6), n)
        x += w + 6
    made.notes.append(f"Each name clips onto a stem about {s['stem_mm']:g} mm thick. Print one and try it: if it is loose or tight, change the stem size.")
    return made


def weld_score(s, output):
    """Laser only: the words cut out round a smooth outline, with each letter scored on the wood."""
    made = Made()
    text = text2d.text_shape(s["text"], s["font"], s["letter_mm"], spacing=s["spacing"] / 100)
    if text.is_empty():
        made.warnings.append("Type the words first.")
        return made
    text = curved(with_picture(bolder(text, s["weight"]), s["picture"], "after", s["letter_mm"]), s["curve"])
    outline = blob(text, s["border"])
    made.cut(with_loop(outline, s["hole"], 4.0) if s["hole"] != "none" else outline)
    made.cut(text, "score")
    return made


def picture_puzzle(s, output, folder=None, bed=None):
    from . import puzzle
    made = Made()
    return puzzle.make({**s, "_bed": bed}, output, folder, made)


# every template: what it is, which of 3D and laser it makes, its fields, and the function that builds it
TEMPLATES = {
    "name_sign": {
        "title": "Name sign", "group": "Names and text", "outputs": ["3d", "laser"], "build": name_sign,
        "about": "Words on a backing: follow the letters, or pick a shape. Two colours when printed.",
        "fields": [TEXT("Lilly", lines=True), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 20, 4, 200),
                   CHOICE("backing", "Backing", "outline", BACKINGS), MM("border", "Space round the words", 4, 0, 60),
                   CHOICE("picture", "Little picture", "none", PICTURES), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1),
                   F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   CHOICE("hole", "Hanging hole", "none", {"none": "None", "top": "At the top", "corners": "Two corners"}),
                   MM("hole_mm", "Hole size", 4, 2, 12), F("spacing", "Letter spacing (%)", "number", 0, min=-30, max=60, step=1),
                   only(MM("base_t", "Backing thickness", 3, 0.6, 20), "3d"), only(MM("letters_t", "Letters stand up", 1.2, 0.4, 10), "3d"),
                   SLOT("base_slot", "Backing colour", 2), SLOT("letter_slot", "Letters colour", 1),
                   only(CHOICE("letters", "Letters", "engrave", {"engrave": "Engrave", "score": "Score outline", "cut": "Cut out to glue on"}), "laser")]},
    "script_name": {
        "title": "Joined-up name", "group": "Names and text", "outputs": ["3d", "laser"], "build": script_name,
        "about": "A name cut out as one piece: the letters join up, and loose dots are tied on.",
        "fields": [TEXT("Lilly Mae"), FONT("Pacifico"), MM("letter_mm", "Letter height", 30, 6, 250),
                   CHOICE("bar", "Bar along the bottom", "auto", {"auto": "Only if needed", "always": "Always", "never": "Never"}),
                   CHOICE("dots", "Dots on i and j", "join", {"join": "Tie them on", "drop": "Leave them off", "keep": "Keep loose"}),
                   CHECK("outline", "Smooth outline behind the name (two colours or two layers)", True), MM("border", "Outline thickness", 3, 1, 15),
                   CHOICE("picture", "Little picture", "none", PICTURES), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1), F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   only(MM("base_t", "Outline thickness (height)", 2.5, 1, 10), "3d"), only(MM("thick", "Name thickness", 1.5, 0.6, 20), "3d"),
                   SLOT("base_slot", "Outline colour", 2), SLOT("slot", "Name colour", 1)]},
    "keychain": {
        "title": "Keychain", "group": "Names and text", "outputs": ["3d", "laser"], "build": keychain,
        "about": "A name with a thick, smooth outline in a second colour and a ring loop. Fatten the letters, curve the name, add a little picture.",
        "fields": [TEXT("Ethan"), FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 14, 5, 60),
                   CHOICE("picture", "Little picture", "none", PICTURES), CHOICE("picture_at", "Picture goes", "after", {"after": "After the name", "before": "Before the name"}),
                   MM("border", "Outline thickness", 3.2, 1, 12), CHECK("smooth", "Smooth outline (no dips between letters)", True),
                   MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1), F("curve", "Curve the name (%)", "number", 0, min=-100, max=100, step=5),
                   F("spacing", "Letter spacing (%)", "number", -4, min=-30, max=40, step=1),
                   CHOICE("style", "Shape", "outline", {"outline": "Outline round the letters", "tag": "Rounded tag"}),
                   CHOICE("loop", "Ring loop", "left", {"left": "On the left", "right": "On the right", "top": "On top", "none": "No loop"}),
                   MM("hole_mm", "Ring hole", 4.5, 2.5, 10),
                   only(MM("base_t", "Outline thickness (height)", 3, 1, 8), "3d"), only(MM("letters_t", "Letters stand up", 1.4, 0.4, 5), "3d"),
                   SLOT("base_slot", "Outline colour", 7), SLOT("letter_slot", "Letters colour", 1),
                   only(CHOICE("letters", "Letters", "engrave", {"engrave": "Engrave", "score": "Score outline", "layer": "Cut as a second layer"}), "laser")]},
    "big_letter": {
        "title": "Big letter with a name", "group": "Names and text", "outputs": ["3d", "laser"], "build": big_letter,
        "about": "A big initial with the name across it, as two pieces that fit together.",
        "fields": [F("initial", "Initial", "text", "L"), TEXT("Lilly"), F("letter_font", "Letter font", "font", "Abril Fatface"),
                   F("name_font", "Name font", "font", "Pacifico"), MM("size", "Letter height", 100, 30, 250),
                   F("name_scale", "Name size (% of the letter)", "number", 32, min=10, max=80, step=1),
                   MM("name_border", "Outline round the name", 3, 1, 12), F("name_lift", "Name up or down (%)", "number", 0, min=-40, max=40, step=2),
                   MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1),
                   only(MM("base_t", "Letter thickness", 6, 2, 25), "3d"), only(MM("name_t", "Name stands up", 2, 0.6, 10), "3d"),
                   SLOT("letter_slot", "Letter filament", 3), SLOT("name_slot", "Name filament", 1)]},
    "balloon_letters": {
        "title": "Balloon letters", "group": "Names and text", "outputs": ["3d"], "build": balloon_letters,
        "about": "Puffy balloon-style letters and numbers, flat underneath.",
        "fields": [TEXT("Mia"), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 40, 10, 200),
                   F("puff", "Puffiness (%)", "number", 22, min=5, max=45, step=1), MM("base_t", "Flat edge height", 1.2, 0, 10),
                   F("spacing", "Letter spacing (%)", "number", 8, min=-20, max=60, step=1), SLOT("slot", "Filament", 2)]},
    "cake_topper": {
        "title": "Cake topper", "group": "Names and text", "outputs": ["3d", "laser"], "build": cake_topper,
        "about": "Words on one or two stakes, as one piece. One, two or three lines.",
        "fields": [TEXT("Happy\nBirthday", lines=True), FONT("Pacifico"), MM("width", "Width", 140, 40, 300),
                   CHOICE("stakes", "Stakes", 2, {1: "One", 2: "Two"}), MM("stake_mm", "Stake length", 60, 20, 150),
                   CHECK("layered", "Layered: words on a smooth outline (two colours or two layers)", True), MM("border", "Outline thickness", 3, 1, 12),
                   MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1), F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   only(MM("thick", "Back thickness", 3, 1.5, 8), "3d"), only(MM("top_t", "Words stand up", 1.2, 0.4, 5), "3d"),
                   SLOT("base_slot", "Back colour", 4), SLOT("slot", "Words colour", 1)]},
    "name_plate": {
        "title": "Name plate", "group": "Names and text", "outputs": ["3d", "laser"], "build": name_plate,
        "about": "A name plate for a desk, a shelf or a door: a soft plaque with a raised frame and name, standing in its own "
                 "leaning stand or hung by keyholes. Or laser cut with a slotted foot.",
        "fields": [TEXT("Mia", lines=True), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 26, 5, 60), LAYOUT("first"),
                   CHOICE("picture", "Little picture after the name", "star", PICTURES), CHECK("frame", "A frame round the name", True),
                   when(CHOICE("frame_style", "Frame style", "plaque", {"plaque": "Bold rounded (scooped corners when laser cut)",
                                                                         "double": "Double line", "line": "One line"}), frame=[True]),
                   MM("width", "Plate width", 130, 40, 300), MM("height", "Plate height", 56, 15, 120), MM("border", "Space round the words", 10, 2, 40),
                   MM("corner", "Corner rounding", 8, 0, 20),
                   only(CHOICE("hang", "How it stands or hangs", "stand", {"stand": "In its own leaning stand", "keyhole": "Keyholes in the back (for a door)",
                                                                           "both": "Both"}), "3d"),
                   only(F("lean", "Lean back (degrees)", "number", 15, min=0, max=30, step=1), "3d"),
                   only(MM("thick", "Plate thickness", 4, 3, 8), "3d"), only(MM("letters_t", "Name and frame stand up", 1.2, 0.4, 3), "3d"),
                   only(MM("material", "Material thickness", 3, 1, 12), "laser"),
                   SLOT("base_slot", "Plate and stand filament", 3), SLOT("letter_slot", "Name and frame filament", 1),
                   only(SLOT("picture_slot", "Picture filament", 2), "3d")]},
    "text_maker": {
        "title": "Text maker", "group": "Names and text", "outputs": ["3d", "laser"], "build": text_maker,
        "about": "Any words in any font, as solid text or a block of text on a back plate.",
        "fields": [TEXT("Be kind", lines=True), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 15, 3, 200),
                   CHOICE("align", "Line up the lines", "center", {"left": "Left", "center": "Middle", "right": "Right"}),
                   F("spacing", "Letter spacing (%)", "number", 0, min=-30, max=60, step=1), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1), F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   only(CHECK("plate", "Back plate behind the words", True), "3d"), only(MM("border", "Back plate border", 2, 0.5, 20), "3d"),
                   only(MM("base_t", "Back plate thickness", 1.5, 0.6, 10), "3d"), only(MM("letters_t", "Letter thickness", 2, 0.4, 20), "3d"),
                   SLOT("base_slot", "Back plate filament", 1), SLOT("letter_slot", "Letters filament", 3),
                   only(CHOICE("laser", "Letters", "engrave", {"engrave": "Engrave", "cut": "Cut out"}), "laser"),
                   only(CHOICE("laser_plate", "Plate round the words", "rounded", {"rounded": "Rounded rectangle", "outline": "Follow the words",
                                                                                   "none": "None (engrave something you have)"}), "laser")]},
    "letter_beads": {
        "title": "Letter beads and tiles", "group": "Names and text", "outputs": ["3d", "laser"], "build": letter_beads,
        "about": "Soft pillow beads or tiles, one per letter, the letter raised on top in a second colour. Beads have a cord hole "
                 "and come with a tray to keep the set in.",
        "fields": [TEXT("LOVE", label="Letters"), FONT("Fredoka Bold"), CHOICE("kind", "Kind", "bead", {"bead": "Beads (cord hole)", "tile": "Flat tiles"}),
                   CHOICE("shape", "Shape", "square", {"square": "Soft square", "round": "Round"}), MM("size", "Size", 14, 8, 40),
                   only(MM("thick", "Thickness", 9, 2, 20), "3d"), only(MM("hole_mm", "Cord hole", 3, 2, 6), "3d"),
                   only(CHOICE("colours", "Bead colours", "mixed", {"mixed": "A mix of four colours", "one": "All one colour"}), "3d"),
                   only(CHECK("tray", "A tray to keep them in (beads)", True), "3d"),
                   SLOT("tile_slot", "Bead filament (1 = the mix)", 1), SLOT("letter_slot", "Letter filament", 3)]},
    "stamp": {
        "title": "Custom stamp", "group": "Names and text", "outputs": ["3d"], "build": stamp,
        "about": "A one-piece stamp for clay, soap, dough or ink: your words raised back to front on a block, with a fluted "
                 "handle. Prints with no supports and nothing to glue.",
        "fields": [TEXT("Mia", lines=True), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 12, 3, 40),
                   CHOICE("use", "What it stamps", "clay", {k: v[0] for k, v in STAMP_USES.items()}),
                   CHOICE("frame", "Frame round the words", "rectangle", {"none": "None", "rectangle": "Rectangle", "oval": "Oval"}),
                   MM("border", "Space round the words", 3, 1, 20), MM("relief", "How far the words stand up", 1.4, 0.8, 5),
                   CHECK("top_words", "Words on top of the handle (to know which way is up)", True),
                   SLOT("face_slot", "Face filament (for looks)", 2)]},
    "drink_markers": {
        "title": "Drink markers", "group": "Names and text", "outputs": ["3d"], "build": drink_markers,
        "about": "A name on a little clip for each glass. One name per line.",
        "fields": [TEXT("Ana\nBen\nCleo", label="Names, one per line", lines=True), FONT("Pacifico"), MM("letter_mm", "Letter height", 9, 5, 25),
                   MM("stem_mm", "Glass stem thickness", 7, 3, 20), MM("thick", "Thickness", 2.5, 1.5, 6), SLOT("slot", "Filament", 2)]},
    "picture_puzzle": {
        "title": "Picture puzzle", "group": "Puzzles", "outputs": ["3d", "laser"], "build": picture_puzzle, "needs_folder": True,
        "about": "A chunky kids' tray puzzle from a picture: yours, or one ChatGPT makes. The picture's colours print on top of the pieces.",
        "fields": [F("picture", "Picture", "picture", "sample:reindeer"),
                   CHOICE("difficulty", "How hard", "medium", {"easy": "Easy (about 6 pieces)", "medium": "Medium (about 12 pieces)", "hard": "Hard (about 20 pieces)"}),
                   MM("size", "Puzzle size (longest side)", 160, 60, 300, step=5),
                   CHOICE("shape", "Puzzle shape", "subject", {"subject": "Shaped like the picture", "rounded": "Rounded rectangle",
                                                              "rectangle": "Rectangle", "circle": "Circle"}),
                   F("colours", "Colours to print", "number", 6, min=2, max=8, step=1),
                   CHECK("big", "Keep every piece bigger than the small-parts size check (joins small ones)", True),
                   CHECK("follow", "Also cut along the colours", False),
                   MM("rim", "Lip width (round the tray)", 2.4, 1.6, 20, step=0.2),
                   only(MM("thick", "Piece thickness", 6, 3, 40), "3d"),
                   only(F("lip_pct", "Lip height (% of the piece thickness)", "number", 75, min=20, max=100, step=5), "3d"),
                   only(MM("floor", "Tray floor thickness", 2.4, 1.8, 6), "3d"), only(MM("inlay", "How deep the colours go", 0.8, 0.4, 2, step=0.1), "3d"),
                   only(MM("loose", "Extra looseness round each piece", 0.2, 0, 1, step=0.05), "3d"),
                   only(CHOICE("floor_art", "Tray floor shows", "lines", {"lines": "Where each piece goes (grooves)", "colours": "The picture in colour",
                                                                         "plain": "Nothing"}), "3d"),
                   SLOT("tray_slot", "Tray colour", 8),
                   only(MM("material", "Material thickness", 3, 1, 12), "laser"), only(MM("laser_gap", "Extra gap round each piece", 0, 0, 1, step=0.05), "laser"),
                   only(CHOICE("details", "Colour details", "engrave", {"engrave": "Engrave dark parts, score the rest", "score": "Score the colour lines (to paint)",
                                                                       "none": "Plain"}), "laser")]},
    "weld_score": {
        "title": "Weld and score name", "group": "Laser only", "outputs": ["laser"], "build": weld_score,
        "about": "The words cut out round their outline, with each letter scored on the wood.",
        "fields": [TEXT("Lilly", lines=True), FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 30, 6, 250),
                   MM("border", "Outline width", 4, 1, 20), F("spacing", "Letter spacing (%)", "number", -3, min=-30, max=60, step=1),
                   CHOICE("picture", "Little picture", "none", PICTURES), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1), F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   CHOICE("hole", "Hanging hole", "none", {"none": "None", "top": "On top", "left": "On the left"})]},
}


def defaults(template_id):
    return {f["key"]: f["default"] for f in TEMPLATES[template_id]["fields"]}


def clean_settings(template_id, given):
    """The template's settings: anything missing takes its default, numbers are kept in range, choices must be offered."""
    out = defaults(template_id)
    for f in TEMPLATES[template_id]["fields"]:
        k = f["key"]
        if k not in (given or {}):
            continue
        v = given[k]
        try:
            if f["kind"] in ("mm", "number"):
                v = min(f.get("max", 1e9), max(f.get("min", -1e9), float(v)))
            elif f["kind"] == "slot":
                v = min(8, max(1, int(v)))
            elif f["kind"] in ("picture", "model", "vector"):
                v = str(v)[:200]
            elif f["kind"] == "layers":                      # a list of layers, as JSON (the tool checks each one)
                v = v if isinstance(v, str) else __import__("json").dumps(v)
                v = v[:20000]
            elif f["kind"] == "check":
                v = bool(v) if not isinstance(v, str) else v.strip().lower() in ("yes", "true", "on", "1")
            elif f["kind"] == "choice":
                keys = list(f["options"])
                v = next((o for o in keys if str(o) == str(v)), f["default"])
            else:
                v = str(v)[:400]
        except (TypeError, ValueError):
            v = f["default"]
        out[k] = v
    return out


def make(template_id, settings, output, folder=None, bed=None):
    """Make a template. `folder` is the project's folder (for a puzzle's picture), `bed` the printer's bed size.
    A 3D print then gets its colour set (review item E1), unless its colours come from a picture."""
    made, output = _make(template_id, settings, output, folder=folder, bed=bed)
    if output == "3d" and made is not None and made.palette is None and "palette" in {f["key"] for f in TEMPLATES[template_id]["fields"]}:
        from . import palettes
        made.palette = palettes.colours_for(template_id, clean_settings(template_id, settings).get("palette"))
    return made, output


def _make(template_id, settings, output, folder=None, bed=None):
    t = TEMPLATES[template_id]
    if output not in t["outputs"]:
        output = t["outputs"][0]
    s = clean_settings(template_id, settings)
    if t.get("big"):                                  # a big toy: your bed, and anything bigger than it cut to fit
        from . import bedfit
        bed = bedfit.choose(s, bed)
        made = t["build"](s, output, folder=folder, bed=bed)
        return (bedfit.fit(made, bed) if output == "3d" else made), output
    if t.get("needs_folder"):
        return t["build"](s, output, folder=folder, bed=bed), output
    return t["build"](s, output), output


def catalogue():
    """The gallery for the page."""
    out = []
    for tid, t in TEMPLATES.items():
        out.append({"id": tid, "title": t["title"], "group": t["group"], "about": t["about"], "outputs": t["outputs"],
                    "fields": [{k: (list(v.items()) if k == "options" else v) for k, v in f.items()} for f in t["fields"]]})
    return out


THUMBS = Path(__file__).resolve().parent.parent / "thumbs"
THUMB_VERSION = 28                     # bump when the pictures are drawn differently, so old ones are drawn again
THUMB_LOOK = {1: "#d6b083", 2: "#3b2a1e", 3: "#2a5bd7"}          # laser designs: wood, engraving, score lines


STANDS_UP, LIES_FLAT = 0.62, 0.28      # taller than the first share of its width or depth: pictured standing, from the
                                       # front; shorter than the second: lying flat, from above; in between, in between


def _paint(dots, near, shade, W, H, depth=False):
    """Paint faces onto a see-through page so that at every dot the face nearest the viewer shows, however the parts
    overlap. dots: each face's three corners on the page; near: how near each corner is; shade: its colour, either one
    colour for the face or one for each corner (then the colour blends smoothly across the face, so a curved wall shows
    no stripes)."""
    page = np.zeros((W * H, 4), dtype=np.uint8)
    best = np.full(W * H, -np.inf)
    x, y = dots[:, :, 0], dots[:, :, 1]
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (y[:, 1] - y[:, 0]) * (x[:, 2] - x[:, 0])
    real = np.abs(area) > 1e-9
    shade = np.asarray(shade, dtype=np.float32)
    if shade.ndim == 2:                                       # one colour for each face: the same at all three corners
        shade = np.repeat(shade[:, None, :], 3, axis=1)
    x, y, near, shade, area = x[real], y[real], near[real], shade[real], area[real]
    x0 = np.clip(np.floor(x.min(axis=1) - 0.5).astype(np.int64), 0, W - 1)
    x1 = np.clip(np.ceil(x.max(axis=1) - 0.5).astype(np.int64), 0, W - 1)
    y0 = np.clip(np.floor(y.min(axis=1) - 0.5).astype(np.int64), 0, H - 1)
    y1 = np.clip(np.ceil(y.max(axis=1) - 0.5).astype(np.int64), 0, H - 1)
    # each side of a face as a line: how far inside it a dot is (0.15 of a dot of give, which closes hairline gaps)
    nxt = [1, 2, 0]
    ex, ey = x[:, nxt] - x, y[:, nxt] - y
    long_ = np.hypot(ex, ey) + 1e-12
    sign = np.sign(area)[:, None]

    def cover(idx, px, py):
        """Which of the faces idx cover the dots (px, py), and how near they are there."""
        cxp, cyp = px + 0.5, py + 0.5
        inside = np.ones(len(idx), dtype=bool)
        w = []
        for e in range(3):
            cross = ex[idx, e] * (cyp - y[idx, e]) - ey[idx, e] * (cxp - x[idx, e])
            inside &= cross * sign[idx, 0] / long_[idx, e] >= -0.15
            w.append(cross)
        a = area[idx]
        # how much of each corner there is at this dot (kept inside the face, so a sliver of a face can't run away)
        w0, w1, w2 = np.clip(w[1] / a, 0, None), np.clip(w[2] / a, 0, None), np.clip(w[0] / a, 0, None)
        total = w0 + w1 + w2
        lost = total < 1e-9
        total = np.where(lost, 1.0, total)
        w0, w1, w2 = np.where(lost, 1 / 3, w0 / total), np.where(lost, 1 / 3, w1 / total), np.where(lost, 1 / 3, w2 / total)
        z = near[idx, 0] * w0 + near[idx, 1] * w1 + near[idx, 2] * w2
        return inside, z, np.stack([w0, w1, w2], axis=1)

    def put(idx, px, py, inside, z, weight):
        at = py[inside] * W + px[inside]
        z, who, weight = z[inside], idx[inside], weight[inside]
        better = z > best[at]
        at, z, who, weight = at[better], z[better], who[better], weight[better]
        by_near = np.argsort(z, kind="stable")               # where two faces want the same dot, the nearer is put last
        at, z, who, weight = at[by_near], z[by_near], who[by_near], weight[by_near]
        best[at] = z
        page[at, :3] = np.clip(np.einsum("nc,ncd->nd", weight, shade[who]), 0, 255).astype(np.uint8)
        page[at, 3] = 255

    wide, tall = x1 - x0 + 1, y1 - y0 + 1
    small = (wide <= 24) & (tall <= 24)
    ids = np.nonzero(small)[0]
    for dy in range(int(tall[ids].max()) if len(ids) else 0):
        row = ids[tall[ids] > dy]
        for dx in range(int(wide[row].max()) if len(row) else 0):
            idx = row[wide[row] > dx]
            px, py = x0[idx] + dx, y0[idx] + dy
            inside, z, weight = cover(idx, px, py)
            put(idx, px, py, inside, z, weight)
    for i in np.nonzero(~small)[0]:                           # the few big faces, each over its own patch of the page
        gy, gx = np.mgrid[y0[i]:y1[i] + 1, x0[i]:x1[i] + 1]
        px, py = gx.reshape(-1), gy.reshape(-1)
        idx = np.full(len(px), i)
        inside, z, weight = cover(idx, px, py)
        put(idx, px, py, inside, z, weight)
    if depth:                                                 # how near the nearest face is at each dot (-inf where there is none)
        return best.reshape(H, W)
    return page.reshape(H, W, 4)


def _split_long(tri, corner, longest):
    """Cut up faces that are long on the page, so shading that changes near an edge stays near that edge. An edge is
    cut in half whenever it is longer than `longest`, the same for both faces that share it, so the faces still meet
    exactly and no hairline cracks open between them. tri: each face's corners; corner: the direction each corner faces."""
    for _ in range(6):
        nxt = np.roll(tri, -1, axis=1)
        long_ = np.linalg.norm(tri - nxt, axis=2) > longest             # sides 0-1, 1-2 and 2-0 of each face
        how_many = long_.sum(axis=1)
        if not how_many.any() or (how_many > 0).sum() > 80000:
            break

        def mid(a, b, na, nb):
            n = na + nb
            return (a + b) / 2, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        out_t, out_c = [tri[how_many == 0]], [corner[how_many == 0]]

        def add(*faces):                                      # each face: three (points, directions) pairs
            for f in faces:
                out_t.append(np.stack([q[0] for q in f], axis=1))
                out_c.append(np.stack([q[1] for q in f], axis=1))
        m = how_many == 3                                     # all three sides long: four faces
        if m.any():
            A, B, C = [(tri[m, i], corner[m, i]) for i in range(3)]
            ab, bc, ca = mid(A[0], B[0], A[1], B[1]), mid(B[0], C[0], B[1], C[1]), mid(C[0], A[0], C[1], A[1])
            add((A, ab, ca), (ab, B, bc), (ca, bc, C), (ab, bc, ca))
        for i in range(3):
            m = (how_many == 1) & long_[:, i]                 # one long side (from corner i to the next): two faces
            if m.any():
                A, B, C = [(tri[m, (i + j) % 3], corner[m, (i + j) % 3]) for j in range(3)]
                ab = mid(A[0], B[0], A[1], B[1])
                add((A, ab, C), (ab, B, C))
            m = (how_many == 2) & ~long_[:, i]                # two long sides (all but the one from corner i): three faces
            if m.any():
                A, B, C = [(tri[m, (i + 1 + j) % 3], corner[m, (i + 1 + j) % 3]) for j in range(3)]
                ab, bc = mid(A[0], B[0], A[1], B[1]), mid(B[0], C[0], B[1], C[1])
                add((ab, B, bc), (A, ab, bc), (A, bc, C))
        tri, corner = np.concatenate(out_t), np.concatenate(out_c)
    return tri, corner


def thumbnail(template_id, width=320, height=210) -> bytes:
    """A small picture (PNG, see-through background) of what a template makes with its starting settings, seen from
    slightly above. Kept in the thumbs folder, so it is only drawn once."""
    import hashlib
    import io
    import json
    from PIL import Image, ImageDraw
    from . import repair
    t = TEMPLATES[template_id]
    key = hashlib.sha1(json.dumps([t["fields"], t["outputs"], THUMB_VERSION], sort_keys=True, default=str).encode()).hexdigest()[:10]
    THUMBS.mkdir(exist_ok=True)
    cached = THUMBS / f"{template_id}-{key}.png"
    if cached.exists():
        return cached.read_bytes()
    output = "3d" if "3d" in t["outputs"] else t["outputs"][0]
    made, output = make(template_id, {}, output, bed=(256.0, 256.0, 256.0))
    if made.home is not None:                                # the tool has a picture of its own (a lamp, shown lit)
        own = (made.home() if callable(made.home) else made.home).convert("RGBA")
        k = min(width * 0.94 / own.width, height * 0.94 / own.height)
        own = own.resize((max(1, int(own.width * k)), max(1, int(own.height * k))), Image.LANCZOS)
        im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        im.paste(own, ((width - own.width) // 2, (height - own.height) // 2), own)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        cached.write_bytes(buf.getvalue())
        return buf.getvalue()
    if output == "3d":
        solids = getattr(made, "home_solids", None) or (made.preview if made.preview is not None else made.solids)   # a picture of just the
        colours = made.palette or colors.SLOT_COLORS        # finished thing, when the 3D view shows more (a kit card's house, not the card)
        colour_of = lambda slot: colours[slot - 1] if slot - 1 < len(colours) else colors.SLOT_COLORS[(slot - 1) % 8]   # noqa: E731
    else:
        solids = made.preview if made.preview is not None else laser_preview(made)
        colour_of = lambda slot: THUMB_LOOK.get(slot, "#999999")      # noqa: E731
    # flat things are seen from above. Things that stand up (a bottle, a birdhouse, a holder) are seen from the front and
    # turned a little, the way you'd photograph them on a table, so the picture shows their shape and not just their top
    boxes = np.array([sol.bounding_box() for _, sol, _ in solids if not sol.is_empty()])
    if not len(boxes):
        return b""
    spans = boxes[:, 3:].max(axis=0) - boxes[:, :3].min(axis=0)
    # (how much it stands up: 0 = flat, seen from above; 1 = standing, seen from the front; boxy things come in between)
    tall = spans[2] / max(spans[0], spans[1], 1e-6)
    up = min(1.0, max(0.0, (tall - LIES_FLAT) / (STANDS_UP - LIES_FLAT))) if output == "3d" else 0.0
    if made.view is not None:
        up = {"front": 1.0, "top": 0.0}[made.view] if isinstance(made.view, str) else min(1.0, max(0.0, float(made.view)))
    tilt = math.radians(32 + 30 * up)
    # (a wide, shallow thing that stands up, like a sign, is turned less, so its words still read straight)
    turn = math.radians(-(12 + 12 * min(1.0, spans[1] / max(spans[0], 1e-6))) * up)
    spin = np.array([[math.cos(turn), -math.sin(turn), 0.0], [math.sin(turn), math.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    # the light comes from the upper left and a little in front, so fronts aren't dark; a standing thing also gets a
    # gentle second light from the right, so the side turned away isn't a black slab
    light = np.array([-0.45, -0.3, 0.84]) * (1 - up) + np.array([-0.3, -0.7, 0.65]) * up
    light = light / np.linalg.norm(light)
    fill = np.array([0.8, -0.5, 0.3]) / np.linalg.norm([0.8, -0.5, 0.3])
    fill_k = 0.24 * up
    eye = np.array([0.0, -math.sin(tilt), math.cos(tilt)])   # towards the viewer
    half = (light + eye) / np.linalg.norm(light + eye)
    parts = []
    for order, (slot, sol, _) in enumerate(solids):
        if sol.is_empty():
            continue
        v, f = repair.from_manifold(sol)
        tri = (v @ spin.T)[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n = n / area
        # smooth shading that keeps corners crisp: each corner of a face takes the average direction of the faces round
        # its point that lean less than 40 degrees from its own face (so a wall never picks up the floor's direction)
        F = len(f)
        longest_edge = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(axis=1)
        needle = area[:, 0] < 1e-5 * longest_edge ** 2          # faces squashed to a line have no reliable direction of their own
        weighted = n * area
        if F <= 400000:
            cv, cf = f.reshape(-1), np.repeat(np.arange(F), 3)
            by_point = np.argsort(cv, kind="stable")
            cv_s, cf_s = cv[by_point], cf[by_point]
            counts = np.bincount(cv, minlength=len(v))
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            d = counts[cv_s]
            rep = np.repeat(np.arange(len(cv_s)), d)
            partner = starts[cv_s[rep]] + (np.arange(len(rep)) - np.repeat(np.cumsum(d) - d, d))
            mine, other = cf_s[rep], cf_s[partner]
            near = (np.einsum("ic,ic->i", n[mine], n[other]) >= math.cos(math.radians(40))) | needle[mine]
            acc = np.zeros((len(cv_s), 3))
            np.add.at(acc, rep[near], weighted[other[near]])
            acc = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
            corner = np.zeros((F * 3, 3))
            corner[by_point] = acc
            corner = corner.reshape(F, 3, 3)
        else:                                                    # a huge model: every face flat (the faces are tiny anyway)
            corner = np.repeat(n[:, None, :], 3, axis=1)
        # a big flat side stays exactly flat: every face lying in a plane that holds a good share of the whole surface
        where = np.round(np.einsum("fc,fc->f", n, tri[:, 0]) / 0.02)
        _, group = np.unique(np.column_stack([np.round(n / 0.002), where]), axis=0, return_inverse=True)
        group = group.reshape(-1)
        big_side = (np.bincount(group, weights=area[:, 0])[group] > 0.06 * area.sum()) & ~needle
        corner = np.where(big_side[:, None, None], n[:, None, :], corner)
        facing = n[:, 2] * math.cos(tilt) - n[:, 1] * math.sin(tilt)
        keep = facing > 0
        tri, corner = tri[keep], corner[keep]
        rgb = np.array(colors.from_hex(colour_of(slot)) or [150, 150, 150], dtype=float)
        gloss = 0.0 if output != "3d" else 30.0 * (0.4 + 0.6 * rgb.max() / 255.0)      # dark colours shine less, or they look like metal
        parts.append((order, tri, corner, rgb, gloss))
    if not parts:
        return b""
    allv = np.vstack([p[1].reshape(-1, 3) for p in parts])
    span_x = np.ptp(allv[:, 0])
    span_y = np.ptp(allv[:, 1] * math.cos(tilt) + allv[:, 2] * math.sin(tilt))
    big = max(2, int(made.fine))
    W, H = width * big, height * big
    k = min((W * 0.9) / max(span_x, 1e-6), (H * 0.86) / max(span_y, 1e-6))
    longest = 14.0 / k                                       # no face longer than this many mm (14 dots on the page)
    drawn = []
    for order, tri, corner, rgb, gloss in parts:
        tri, corner = _split_long(tri, corner, longest)
        lit = np.clip(corner @ light, 0, 1) + fill_k * np.clip(corner @ fill, 0, 1)        # at each corner of each face
        shine = np.clip(corner @ half, 0, 1) ** 28
        sy = tri[:, :, 1] * math.cos(tilt) + tri[:, :, 2] * math.sin(tilt)
        # how near the viewer each corner is; where two parts lie in the very same plane, the one made later shows
        near = tri[:, :, 2] * math.cos(tilt) - tri[:, :, 1] * math.sin(tilt) + order * 0.004
        shade = np.clip(rgb[None, None, :] * (0.5 + 0.56 * lit)[:, :, None] + gloss * shine[:, :, None], 0, 255)
        drawn.append((np.stack([tri[:, :, 0], sy], axis=2), near, shade))
    if not drawn:
        return b""
    xy = np.concatenate([d[0] for d in drawn])
    xs, ys = xy[:, :, 0], xy[:, :, 1]
    k = min((W * 0.9) / max(np.ptp(xs), 1e-6), (H * 0.86) / max(np.ptp(ys), 1e-6))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    dots = np.stack([W / 2 + (xs - cx) * k, H / 2 - (ys - cy) * k], axis=2)
    im = Image.fromarray(_paint(dots, np.concatenate([d[1] for d in drawn]), np.concatenate([d[2] for d in drawn]), W, H), "RGBA")
    # a soft shadow underneath, so it sits on the page instead of floating
    from PIL import ImageChops, ImageFilter
    alpha = im.getchannel("A")
    shadow = ImageChops.offset(alpha, int(W * 0.012), int(H * 0.03)).filter(ImageFilter.GaussianBlur(W * 0.012))
    under = Image.new("RGBA", (W, H), (40, 28, 20, 0))
    under.putalpha(shadow.point(lambda a_: int(a_ * 0.34)))
    im = Image.alpha_composite(under, im)
    im = im.resize((width, height), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    cached.write_bytes(buf.getvalue())
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Laser files: SVG and DXF for LightBurn
# ----------------------------------------------------------------------------
def laser_files(made, path_without_ending):
    """Write the laser layers as an SVG (mm) and a DXF. Each role has its own colour: LightBurn turns colours into layers."""
    import ezdxf
    path = Path(path_without_ending)
    shapes = [(role, cs) for role, cs in made.laser if not cs.is_empty()]
    lines = [(role, pts) for role, pts in getattr(made, "lines", []) if len(pts) >= 2]
    if not shapes and not lines:
        return None, None
    corners = [cs.bounds()[:2] for _, cs in shapes] + [np.min(np.array(p), axis=0) for _, p in lines]
    far = [cs.bounds()[2:] for _, cs in shapes] + [np.max(np.array(p), axis=0) for _, p in lines]
    lo = np.min(corners, axis=0)
    hi = np.max(far, axis=0)
    margin = 2.0
    w, h = hi[0] - lo[0] + 2 * margin, hi[1] - lo[1] + 2 * margin
    tx = lambda p: (p[0] - lo[0] + margin, hi[1] - p[1] + margin)          # noqa: E731  SVG runs downwards
    parts = []
    for role, cs in sorted(shapes, key=lambda rc: ["engrave", "score", "cut"].index(rc[0])):
        d = " ".join("M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in map(tx, poly)) + " Z" for poly in cs.to_polygons() if len(poly) >= 3)
        colour = LASER_COLOURS[role]
        if role == "engrave":
            parts.append(f'<path d="{d}" fill="{colour}" fill-rule="nonzero" stroke="none"/>')
        else:
            parts.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="0.1"/>')
    for role, pts in lines:                                    # lines that don't close up stay open
        d = "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in map(tx, pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{LASER_COLOURS[role]}" stroke-width="0.1"/>')
    svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}mm" height="{h:.3f}mm" '
           f'viewBox="0 0 {w:.3f} {h:.3f}">\n<!-- Made by Articulator. Red = cut, blue = score, black = engrave. -->\n' + "\n".join(parts) + "\n</svg>\n")
    svg_path = path.with_suffix(".svg")
    svg_path.write_text(svg, encoding="utf-8")
    doc = ezdxf.new(units=4)                                   # 4 = millimetres
    msp = doc.modelspace()
    for role in ("cut", "score", "engrave"):
        doc.layers.add(role.upper(), color=LASER_ACI[role])
    for role, cs in shapes:
        for poly in cs.to_polygons():
            if len(poly) >= 3:
                msp.add_lwpolyline([(float(x), float(y)) for x, y in poly], close=True, dxfattribs={"layer": role.upper(), "color": LASER_ACI[role]})
    for role, pts in lines:
        msp.add_lwpolyline([(float(x), float(y)) for x, y in pts], close=False, dxfattribs={"layer": role.upper(), "color": LASER_ACI[role]})
    dxf_path = path.with_suffix(".dxf")
    doc.saveas(dxf_path)
    return svg_path, dxf_path


def laser_preview(made, material_mm=3.0):
    """Something to look at in the 3D view for a laser design: the cut pieces as wood, engraving dark on top, scoring as fine lines."""
    out = []
    # anything a cut line goes all the way round drops out, like on the laser: a cut inside a piece is a hole, and a cut
    # inside that hole is a loose piece again
    rings = [q for role, cs in made.laser if role == "cut" for q in cs.to_polygons()]
    cut = CS(rings, manifold3d.FillRule.EvenOdd) if rings else CS()
    if not cut.is_empty():
        out.append((1, extrude(cut, material_mm), "wood"))
    for role, cs in made.laser:
        if role == "engrave":
            out.append((2, extrude(cs, 0.15, material_mm), "engrave"))
        elif role == "score":
            line = cs.offset(0.25, manifold3d.JoinType.Round) - cs.offset(-0.25, manifold3d.JoinType.Round)
            out.append((3, extrude(line, 0.12, material_mm), "score"))
    from . import drawing
    for role, pts in getattr(made, "lines", []):                # open lines: thin marks on top
        mark = drawing._capsules(pts, False, 0.25)
        if not mark.is_empty():
            out.append((3 if role == "score" else 2, extrude(mark, 0.12, material_mm), role))
    return out


# ----------------------------------------------------------------------------
# Building a maker part: checks, files, and something to look at
# ----------------------------------------------------------------------------
# Remembered builds, so the page doesn't wait for the same thing twice: changing only the colour set re-uses the shapes
# (the print files don't hold colours), and going back to a project, or undoing a change, is instant. Kept in memory
# (a few, with what's needed to write the files again) and on disk in each project's output folder (the last one per part,
# with its files), so opening a project after a restart is quick too.
_BUILT = {}                   # key -> {"result", "made", "ctx", "own_palette"}
_BUILT_MOST = 4
_WRITTEN = {}                 # (folder, part id) -> the key its files in output/ were written for
CACHE_VERSION = 1             # bump when results change shape, so old remembered builds are ignored
_CODE_STAMP = max((f.stat().st_mtime for f in Path(__file__).parent.glob("*.*") if f.suffix in (".py", ".json")), default=0)
                              # (an update changes the code: builds remembered before it are made again)


def _build_key(resolved, part, folder):
    """Everything a build depends on except the colour set: the tool, its settings, the printer, the gaps, and the
    files in the project's folder (pictures and models it may use)."""
    import hashlib
    import json as _json
    from . import calibrate
    tid = part["template"]
    s = dict(clean_settings(tid, part["settings"]))
    s.pop("palette", None)
    files = []
    folder = Path(folder)
    if folder.is_dir():
        for f in sorted(folder.rglob("*")):
            rel = f.relative_to(folder).parts
            if not f.is_file() or rel[0] in ("output", "__pycache__") or f.suffix.lower() in (".yaml", ".yml"):
                continue
            st = f.stat()
            files.append(["/".join(rel), st.st_size, int(st.st_mtime)])
    stuff = {"v": CACHE_VERSION, "code": [THUMB_VERSION, int(_CODE_STAMP)], "tid": tid, "id": part["id"], "s": s, "out": part["output"],
             "bed": list(resolved["printer"]["bed"]), "cal": dict(calibrate.current()), "files": files,
             "project": resolved.get("project")}
    return hashlib.sha1(_json.dumps(stuff, sort_keys=True, default=str).encode()).hexdigest()


def _with_colours(entry, part):
    """A remembered result, fresh for this part's settings and colour set."""
    result = {**entry["result"], "part": part, "outputs": dict(entry["result"]["outputs"]),
              "plates": [dict(p) for p in entry["result"]["plates"]]}
    if not entry["own_palette"] and "palette" in {f["key"] for f in TEMPLATES[part["template"]]["fields"]}:
        from . import colors, palettes
        pal = palettes.colours_for(part["template"], clean_settings(part["template"], part["settings"]).get("palette"))
        result["filaments"] = [pal[i] if i < len(pal) else colors.SLOT_COLORS[i] for i in range(8)]
    return result


def _disk_cache(folder, part):
    return Path(folder) / "output" / f".{part['id']}_remembered.pkl"


def _files_there(result):
    outs = [v for k, v in result["outputs"].items() if k != "folder" and v]
    outs += [p[k] for p in result["plates"] for k in ("stl", "3mf")]
    return bool(outs) and all(Path(x).exists() for x in outs)


def build_part(resolved, part, folder, progress=lambda m: None, write_files=True) -> dict:
    """Build a template part of a project, or hand back the same build remembered from before.
    Returns a result the page understands (kind "maker")."""
    import pickle
    key = _build_key(resolved, part, folder)
    where = (str(folder), part["id"])
    entry = _BUILT.get(key)
    if entry is None and write_files:                    # built in an earlier session: its files are still there
        try:
            with open(_disk_cache(folder, part), "rb") as fh:
                saved = pickle.load(fh)
            if saved.get("key") == key and _files_there(saved["result"]):
                _WRITTEN[where] = key
                entry = {"result": saved["result"], "made": None, "ctx": None, "own_palette": saved["own_palette"]}
        except Exception:                                # noqa: BLE001 - nothing remembered (or from an older version)
            entry = None
    if entry is not None:
        if not write_files:
            return _with_colours(entry, part)
        if _WRITTEN.get(where) == key and _files_there(entry["result"]):
            progress("Using the build from before…")
            return _with_colours(entry, part)
        if entry["made"] is not None:                    # the files were written for something else since: write them again
            progress("Writing the files…")
            result = _with_colours(entry, part)
            result["outputs"] = {k: (v if k == "folder" else None) for k, v in result["outputs"].items()}
            result["plates"] = []
            _write_part_files(resolved, part, folder, result, entry["made"], *entry["ctx"])
            entry["result"] = {**entry["result"], "outputs": dict(result["outputs"]), "plates": [dict(p) for p in result["plates"]],
                               "extra": result.get("extra", [])}
            _WRITTEN[where] = key
            _remember_on_disk(folder, part, key, entry)
            return result
    result, made, ctx = _build_part_fresh(resolved, part, folder, progress)
    result["geo"] = key
    own = True
    if made is not None and made.palette is not None and "palette" in {f["key"] for f in TEMPLATES[part["template"]]["fields"]}:
        from . import palettes
        own = list(made.palette) != list(palettes.colours_for(part["template"], clean_settings(part["template"], part["settings"]).get("palette")))
    entry = {"result": result, "made": made, "ctx": ctx, "own_palette": own}
    if ctx is not None and write_files:
        _write_part_files(resolved, part, folder, result, made, *ctx)
        _WRITTEN[where] = key
    if ctx is not None:
        entry["result"] = {**result, "outputs": dict(result["outputs"]), "plates": [dict(p) for p in result["plates"]]}
        _BUILT[key] = entry
        while len(_BUILT) > _BUILT_MOST:
            _BUILT.pop(next(iter(_BUILT)))
        if write_files:
            _remember_on_disk(folder, part, key, entry)
    return result


def _remember_on_disk(folder, part, key, entry):
    import pickle
    try:
        f = _disk_cache(folder, part)
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "wb") as fh:
            pickle.dump({"key": key, "result": entry["result"], "own_palette": entry["own_palette"]}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:                                    # noqa: BLE001 - remembering is only a speed-up
        pass


def _build_part_fresh(resolved, part, folder, progress=lambda m: None):
    """Build it: (result, made, what writing the files needs) - the last is None when there is nothing to write."""
    from . import checks, joints, repair, threemf
    t = TEMPLATES[part["template"]]
    progress(f"Making the {t['title'].lower()}…")
    bed = resolved["printer"]["bed"]
    if t.get("big"):
        from . import bedfit
        bed = bedfit.choose(clean_settings(part["template"], part["settings"]), bed)
    made, output = make(part["template"], part["settings"], part["output"], folder=folder, bed=bed)
    result = {"kind": "maker", "part": part, "template": part["template"], "output": output, "notes": made.notes,
              "warnings": made.warnings, "checklist": [], "jointed": None, "after": {"size": [0.0, 0.0, 0.0]},
              "outputs": {"stl": None, "3mf": None, "svg": None, "dxf": None, "checks_file": None, "folder": folder / "output"},
              "slots": [], "plates": []}
    if made.palette:
        result["filaments"] = [made.palette[i] if i < len(made.palette) else colors.SLOT_COLORS[i] for i in range(8)]
    if made.preview is not None:
        shown = list(made.preview)
    elif output == "3d":
        shown = list(made.solids)
    else:
        shown = laser_preview(made, float(part["settings"].get("material", 3.0) or 3.0))
    shown = [(slot, sol, name) for slot, sol, name in shown if not sol.is_empty()]
    if not shown:
        result["warnings"] = made.warnings or ["Nothing to make yet."]
        return result, made, None
    lo = np.min([sol.bounding_box()[:3] for _, sol, _ in shown], axis=0)
    hi = np.max([sol.bounding_box()[3:] for _, sol, _ in shown], axis=0)
    move = (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])          # in the middle of the bed, standing on it
    shown = [(slot, sol.translate(move), name) for slot, sol, name in shown]
    v, f, owner = joints.merged([sol for _, sol, _ in shown])
    slot_of_piece = np.array([slot for slot, _, _ in shown], dtype=np.uint8)
    size = [round(float(x), 1) for x in hi - lo]
    result.update({"jointed": {"verts": v, "faces": f, "owner": slot_of_piece[owner], "pieces": len(shown)},
                   "after": {"size": size}, "slots": sorted({slot for slot, _, _ in shown})})
    item = checks._item
    out = []
    if output == "3d":
        sealed = all(repair.manifold_ok(sol) for _, sol, _ in shown)
        out.append(item("pass" if sealed else "warn", "Sealed solid", "Every piece is a sealed solid." if sealed
                        else "A piece did not come out as a sealed solid. Tell Claude: this is a fault in the tool."))
        plates = made.plates or [{"title": "", "objects": [{"parts": made.solids}]}]
        for plate in plates:
            sols = [sol for o in plate["objects"] for _, sol, _ in o["parts"]]
            plo = np.min([sol.bounding_box()[:3] for sol in sols], axis=0)
            phi = np.max([sol.bounding_box()[3:] for sol in sols], axis=0)
            psize = [round(float(x), 1) for x in phi - plo]
            what = (plate["title"] if plate["title"].lower().startswith("plate") else f"The {plate['title'].lower()}") if plate["title"] else "It"
            many = plate["title"].endswith("s")
            is_, fit_ = ("are", "fit the printer") if many else ("is", "fits the printer")
            too_big = any(psize[k] > bed[k] + 1e-6 for k in range(3))
            out.append(item("warn" if too_big else "pass", f"Fits the printer{': ' + plate['title'].lower() if plate['title'] else ''}",
                            f"{what} {is_} {psize[0]:g} x {psize[1]:g} x {psize[2]:g} mm, bigger than the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer. Make it smaller."
                            if too_big else f"{what} {is_} {psize[0]:g} x {psize[1]:g} x {psize[2]:g} mm and {fit_}."))
        from . import estimate
        all_parts = [sol for plate in plates for o in plate["objects"] for _, sol, _ in o["parts"]]
        out.append({**item("pass", "Filament", estimate.words(all_parts) + " " + estimate.time_words(all_parts)
                           + " (a rough guess: your slicer gives the real figure)."), "grams": round(estimate.grams(all_parts), 1)})
        cyl = f"the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep)"
        if made.plates:                                                            # each object is one thing off the bed
            pieces = [union_solids([sol for _, sol, _ in o["parts"]]) for plate in made.plates for o in plate["objects"]]
        else:
            pieces = union_solids([sol for _, sol, _ in made.solids]).decompose()  # the pieces as they come off the bed
        # (specks with no size to speak of, left where two colours meet, aren't pieces; and anything longer than the
        # cylinder's own corner-to-corner can't go in, however it is turned, so it needn't be measured)
        reach = math.hypot(checks.SMALL_ACROSS, checks.SMALL_DEEP)
        pieces = [p for p in pieces if p.volume() > 0.01]
        measured = {}                                      # the same piece turned or moved (a chain's links) is measured once

        def fits(p):
            pv = repair.from_manifold(p)[0]
            spread = np.sort(np.linalg.eigvalsh(np.cov((pv - pv.mean(axis=0)).T)))     # its shape, whichever way it is turned
            key = (round(p.volume(), 1), len(pv), p.num_tri(), *np.round(spread, 2))
            if key not in measured:
                measured[key] = checks.fits_cylinder(pv)["fits"]
            return measured[key]
        small = [p for p in pieces if max(np.subtract(p.bounding_box()[3:], p.bounding_box()[:3])) <= reach and fits(p)]
        out.append(item("warn" if small else "pass", "Small parts (choking hazard for under-3s)",
                        (f"{len(small)} piece{'s' if len(small) != 1 else ''} would fit completely inside {cyl}, the size used to judge choking hazards "
                         "for children under 3. Not for under-3s." if small else f"No piece fits inside {cyl}.")
                        + " This is a size check only, not a safety test or a certification."))
    else:
        roles = sorted({role for role, _ in made.laser})
        words = {"cut": "red lines are cut", "score": "blue lines are scored", "engrave": "black areas are engraved"}
        out.append(item("pass", "Laser layers", "In LightBurn: " + ", ".join(words[r] for r in ["cut", "score", "engrave"] if r in roles)
                        + ". Set each colour's power and speed for your material before cutting."))
        flat = size
        if made.laser:                                   # the cut layout itself, not the 3D view (which may show it put together)
            bs = np.array([cs.bounds() for _, cs in made.laser if not cs.is_empty()])
            flat = [round(float(bs[:, 2].max() - bs[:, 0].min()), 1), round(float(bs[:, 3].max() - bs[:, 1].min()), 1)]
        out.append(item("pass", "Size", f"The design is {flat[0]:g} x {flat[1]:g} mm. Check it fits your laser's bed and your material."))
    for name, first, second, moves in getattr(made, "moves", None) or []:     # hinged tools: how far they really open (CAD A6)
        from . import cad_fits, calibrate
        got = cad_fits.wiggle([first], second, moves, max(0.25, float(calibrate.current()["hinge"])))
        out.append(item("warn" if got["stuck"] else "pass", f"Wiggle it: {name.lower()}", got["text"]))
    for w in made.warnings:
        out.append(item("warn", "Template", w))
    result["checklist"] = out
    return result, made, (output, bed, shown, v, f, out)


def _write_part_files(resolved, part, folder, result, made, output, bed, shown, v, f, out):
    """Write a built part's print (or laser) files and its checks into the project's output folder."""
    from . import checks, joints, repair, threemf
    t = TEMPLATES[part["template"]]
    folder = Path(folder)
    if True:
        o = folder / "output"
        o.mkdir(parents=True, exist_ok=True)
        stem = o / part["id"]
        if output == "3d":                       # print files from an earlier build (say, more plates than now) would only confuse
            for ending in ("stl", "3mf"):
                for old in list(o.glob(f"{part['id']}_*.{ending}")) + [stem.with_suffix("." + ending)]:
                    old.unlink(missing_ok=True)
        if output == "3d" and made.plates:
            import trimesh
            for plate in made.plates:
                pstem = o / f"{part['id']}_{plate['id']}"
                objects = []
                for obj in plate["objects"]:
                    parts = []
                    for slot, sol, name in obj["parts"]:
                        pv, pf = repair.from_manifold(sol)
                        parts.append({"name": name, "slot": slot, "verts": pv, "faces": pf})
                    objects.append({"name": obj["name"], "parts": parts})
                whole = union_solids([sol for obj in plate["objects"] for _, sol, _ in obj["parts"]])
                wv, wf = repair.from_manifold(whole)
                trimesh.Trimesh(wv, wf, process=False).export(pstem.with_suffix(".stl"))
                threemf.write(pstem.with_suffix(".3mf"), objects, bed, title=f"{t['title']} - {plate['title'].lower()}")
                result["plates"].append({"title": plate["title"], "stl": pstem.with_suffix(".stl"), "3mf": pstem.with_suffix(".3mf")})
            result["outputs"].update(stl=result["plates"][0]["stl"], **{"3mf": result["plates"][0]["3mf"]})
        elif output == "3d":
            import trimesh
            printed, fv, ff = shown, v, f
            if made.preview is not None:          # the 3D view may show it in use; the print files keep it the way it prints
                sols = [(sl, so, nm) for sl, so, nm in made.solids if not so.is_empty()]
                plo = np.min([so.bounding_box()[:3] for _, so, _ in sols], axis=0)
                phi = np.max([so.bounding_box()[3:] for _, so, _ in sols], axis=0)
                mv = (-(plo[0] + phi[0]) / 2, -(plo[1] + phi[1]) / 2, -plo[2])
                printed = [(sl, so.translate(mv), nm) for sl, so, nm in sols]
                fv, ff, _ = joints.merged([so for _, so, _ in printed])
            trimesh.Trimesh(fv, ff, process=False).export(stem.with_suffix(".stl"))
            objects = [{"name": t["title"], "parts": []}]
            for slot, sol, name in printed:
                pv, pf = repair.from_manifold(sol)
                objects[0]["parts"].append({"name": name, "slot": slot, "verts": pv, "faces": pf})
            threemf.write(stem.with_suffix(".3mf"), objects, bed, title=t["title"])
            result["outputs"].update(stl=stem.with_suffix(".stl"), **{"3mf": stem.with_suffix(".3mf")})
        else:
            svg, dxf = laser_files(made, stem)
            result["outputs"].update(svg=svg, dxf=dxf)
        result["extra"] = []
        for name, data, what in made.extra_files:
            f = o / f"{part['id']}_{name}"
            f.write_bytes(data)
            result["extra"].append({"file": f, "what": what})
        cf = o / f"{part['id']}_checks.txt"
        cf.write_text(checks.checks_text(resolved["project"], out), encoding="utf-8")
        result["outputs"]["checks_file"] = cf


def drop_specks(solid, least=0.5):
    """A solid without the tiny loose specks a cut can leave behind (pieces smaller than `least` cubic mm)."""
    if solid.is_empty():
        return solid
    parts = solid.decompose()
    if len(parts) < 2:
        return solid
    keep = [q for q in parts if q.volume() >= least]
    return union_solids(keep) if keep else solid


def union_solids(solids):
    solids = [s for s in solids if not s.is_empty()]
    if not solids:
        return manifold3d.Manifold()
    out = solids[0]
    for s in solids[1:]:
        out = out + s
    return out


# Batch 2: ornaments, tags and gifts live in their own file; loading it adds them to the library
from . import gifts  # noqa: E402,F401
from . import boxes  # noqa: E402,F401  Batch 3: boxes and storage
from . import pictures  # noqa: E402,F401  Batch 4: pictures and photos
from . import games  # noqa: E402,F401  Batch 5: games and puzzles
from . import holders  # noqa: E402,F401  Batch 6: holders that fit real things
from . import workshop  # noqa: E402,F401  Batch 7: workshop tools
from . import party, more_gifts, gridbins, fidgets, more_boxes, more_pictures, more_toys, splitter, laser_tools, textures, more_holders, wearables, marble, modular, tricks, slotted, cutters, ball_lamp, pendant, flappers, scenes, extras, dollhouse, furniture, kitcard, gameset, chess, lampshade, relief, wordshape, dough_kit, wrapwing, shop_goods, pretend_shop  # noqa: E402,F401  extras: party glasses, tote charms, earrings, bookmarks, clocks, grid storage


# Big toys: choose your printer's bed, and anything bigger than it is cut to fit, with dovetails (app/bedfit.py)
BIG_TOYS = ("dollhouse", "dollhouse_furniture", "chess_set")


def _mark_big():
    from . import bedfit
    for tid in BIG_TOYS:
        if tid in TEMPLATES and not TEMPLATES[tid].get("big"):
            TEMPLATES[tid]["big"] = True
            TEMPLATES[tid]["fields"] = list(TEMPLATES[tid]["fields"]) + bedfit.fields()


_mark_big()


def _add_palettes():
    """Every 3D tool whose colours don't come from a picture gets a "Colours" choice, starting with the set that suits it."""
    from . import palettes
    for tid, t in TEMPLATES.items():
        if tid in palettes.DEFAULTS and "3d" in t["outputs"] and not any(f["key"] == "palette" for f in t["fields"]):
            more = {"only": "3d"} if len(t["outputs"]) > 1 else {}
            t["fields"] = list(t["fields"]) + [F("palette", "Colours", "choice", palettes.default_for(tid), options=palettes.options(), **more)]


_add_palettes()
