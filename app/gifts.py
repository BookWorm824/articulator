"""The maker library, Batch 2: ornaments, tags and gifts (the plan: articulator-plan-makers.md).

Every template here is one you change: type the names, pick the shape, font and sizes. They use the same shape kit and
the same 3D / laser outputs as Batch 1 (makers.py), and are added to its TEMPLATES list.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

from . import makers, text2d
from .makers import (CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, blob, bolder, centred, circle, curved, extrude, heart,
                     only, poly, rounded_rect, scalloped, size_of, star, union)

GROUP = "Ornaments, tags and gifts"
ROUND = manifold3d.JoinType.Round


def soft(cs, r):
    """Round every corner of a shape by about r mm (inside and outside corners)."""
    if cs.is_empty() or r <= 0:
        return cs
    return cs.offset(r, ROUND, circular_segments=48).offset(-2 * r, ROUND, circular_segments=48).offset(r, ROUND, circular_segments=48)


def fitted(cs, w, h):
    """A shape scaled to w x h mm and centred."""
    if cs.is_empty():
        return cs
    bw, bh = size_of(cs)
    return centred(cs.scale((w / bw, h / bh)))


# ----------------------------------------------------------------------------
# Ornament shapes: each fills about w x h mm, centred; TEXT_BOX says where words sit best (centre and size, as shares)
# ----------------------------------------------------------------------------
def bauble(w, h):
    d = min(w, h * 0.86)
    body = circle(d).translate((0, -(h - d) / 2))
    cap = rounded_rect(d * 0.3, h - d + d * 0.12, d * 0.05).translate((0, h / 2 - (h - d + d * 0.12) / 2))
    return union(body, cap)


# Outlines drawn by a designer's hand rather than worked out from sums: silhouettes ChatGPT drew for Articulator, traced
# once and kept in ornament_shapes.json (each a list of points, one unit tall, centred). Nothing is fetched when you use them.
def _drawn_shapes():
    import json
    from pathlib import Path
    try:
        return json.loads((Path(__file__).resolve().parent / "ornament_shapes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


DRAWN = _drawn_shapes()


def drawn(name, w, h):
    """A drawn outline scaled to fit inside w x h mm (keeping its own proportions), or None if there isn't one."""
    pts = DRAWN.get(name)
    if not pts:
        return None
    cs = centred(poly([tuple(p) for p in pts]))
    bw, bh = size_of(cs)
    k = min(w / bw, h / bh)
    return cs.scale((k, k))


def bend(a, c, b, n=18):
    """Points along a smooth bend from a to b that leans towards c (a to b themselves: a is included, b is not)."""
    out = []
    for k in range(n):
        u = k / n
        out.append(((1 - u) ** 2 * a[0] + 2 * u * (1 - u) * c[0] + u * u * b[0], (1 - u) ** 2 * a[1] + 2 * u * (1 - u) * c[1] + u * u * b[1]))
    return out


def both_sides(right):
    """A whole outline from its right-hand half (points from the top middle round to the bottom middle)."""
    left = [(-x, y) for x, y in reversed(right) if x > 1e-9]
    return poly(right + left)


def pill(a, b, r):
    """A sausage shape: everything within r of the line from a to b."""
    return union(CS.circle(r, 64).translate(a), CS.circle(r, 64).translate(b)).hull()


def tree(w, h):
    """A Christmas tree with three sweeping tiers of branches, each tucking in under the one above, on a short trunk."""
    if "tree" in DRAWN:
        return drawn("tree", w, h)
    top, t1, u1, t2, u2, t3, foot = (0.0, 0.5), (0.27, 0.17), (0.2, 0.155), (0.4, -0.1), (0.31, -0.115), (0.5, -0.38), (0.09, -0.37)
    right = (bend(top, (0.09, 0.32), t1) + bend(t1, (0.24, 0.14), u1) + bend(u1, (0.28, 0.02), t2) + bend(t2, (0.36, -0.13), u2)
             + bend(u2, (0.38, -0.25), t3) + bend(t3, (0.3, -0.42), foot) + [foot, (0.09, -0.5), (0.0, -0.5)])
    cs = both_sides(right)
    cs = cs.offset(-0.022, ROUND, circular_segments=48).offset(0.022, ROUND, circular_segments=48)      # rounded branch tips
    return fitted(cs, w, h)


def stocking(w, h):
    """A stocking with a turned-over cuff, a rounded heel and a plump toe."""
    if "stocking" in DRAWN:
        return drawn("stocking", w, h)
    pts = ([(-0.2, 0.34)] + bend((-0.2, -0.02), (-0.2, -0.2), (-0.27, -0.3)) + bend((-0.27, -0.3), (-0.31, -0.47), (-0.12, -0.5))
           + bend((-0.12, -0.5), (0.1, -0.52), (0.3, -0.5)) + bend((0.3, -0.5), (0.52, -0.47), (0.5, -0.3))
           + bend((0.5, -0.3), (0.47, -0.15), (0.3, -0.14)) + bend((0.3, -0.14), (0.2, -0.13), (0.2, -0.02)) + [(0.2, -0.02), (0.2, 0.34)])
    cuff = rounded_rect(0.56, 0.2, 0.07).translate((0.0, 0.4))
    return fitted(soft(union(poly(pts), cuff), 0.012), w, h)


def mitten(w, h):
    """A mitten: a rounded hand, a thumb sticking out to one side and a wider cuff."""
    if "mitten" in DRAWN:
        return drawn("mitten", w, h)
    hand = pill((0.06, -0.14), (0.06, 0.2), 0.27)
    thumb = pill((-0.1, -0.1), (-0.36, 0.1), 0.105)
    cuff = rounded_rect(0.64, 0.2, 0.07).translate((0.06, -0.4))
    return fitted(soft(union(hand, thumb, cuff), 0.025), w, h)


def bell(w, h):
    """A bell: a rounded crown, sides that sweep out to a flared lip, a clapper below and a little knob on top."""
    if "bell" in DRAWN:
        return drawn("bell", w, h)
    right = (bend((0.0, 0.4), (0.19, 0.41), (0.215, 0.24)) + bend((0.215, 0.24), (0.235, 0.0), (0.28, -0.14))
             + bend((0.28, -0.14), (0.33, -0.29), (0.47, -0.33)) + bend((0.47, -0.33), (0.5, -0.39), (0.42, -0.4)) + [(0.42, -0.4), (0.0, -0.4)])
    body = both_sides(right)
    knob = CS.circle(0.062, 48).translate((0, 0.44))
    clapper = CS.circle(0.085, 48).translate((0, -0.415))
    return fitted(soft(union(body, knob, clapper), 0.012), w, h)


def house(w, h):
    """A little house: walls, a roof that overhangs them and a chimney."""
    if "house" in DRAWN:
        return drawn("house", w, h)
    walls = rounded_rect(0.8, 0.56, 0.03).translate((0, -0.22))
    roof = poly([(0.0, 0.5), (0.52, 0.06), (0.47, 0.0), (-0.47, 0.0), (-0.52, 0.06)])
    chimney = rounded_rect(0.12, 0.26, 0.015).translate((0.26, 0.3))
    return fitted(soft(union(walls, roof, chimney), 0.014), w, h)


def snowflake_shape(w, h):
    """A snowflake: six arms, each with two pairs of little branches, round a disc for the words."""
    if "snowflake" in DRAWN:
        return drawn("snowflake", w, h)
    arm = union(pill((0, 0), (0, 0.5), 0.034),
                *[pill((0, y), (sx * reach * 0.77, y + reach * 0.64), 0.03) for y, reach in ((0.33, 0.13), (0.41, 0.085)) for sx in (-1, 1)])
    flake = union(*[arm.rotate(60 * k) for k in range(6)], CS.circle(0.285, 128))
    return fitted(soft(flake, 0.008), w, h)


def gingerbread(w, h):
    """A gingerbread person: a big round head, a plump body and short, rounded arms and legs."""
    if "gingerbread" in DRAWN:
        return drawn("gingerbread", w, h)
    head = CS.circle(0.185, 96).translate((0, 0.3))
    body = pill((0, 0.1), (0, -0.1), 0.17)
    arms = [pill((sx * 0.08, 0.08), (sx * 0.37, 0.14), 0.088) for sx in (-1, 1)]
    legs = [pill((sx * 0.08, -0.14), (sx * 0.19, -0.4), 0.098) for sx in (-1, 1)]
    return fitted(soft(union(head, body, *arms, *legs), 0.03), w, h)


def soft_star(w, h):
    """A five-pointed star with plump arms and rounded points."""
    cs = star(1.0, 1.0, 5, 0.52)
    cs = cs.offset(-0.035, ROUND, circular_segments=64).offset(0.035, ROUND, circular_segments=64)      # round the points
    cs = cs.offset(0.02, ROUND, circular_segments=64).offset(-0.02, ROUND, circular_segments=64)        # and ease the inside corners
    return fitted(cs, w, h)


SHAPES = {
    "circle": ("Circle", lambda w, h: circle(min(w, h)), (0, 0, 0.74, 0.56)),
    "bauble": ("Bauble", bauble, (0, -0.07, 0.7, 0.5)),
    "star": ("Star", soft_star, (0, -0.04, 0.44, 0.26)),
    "heart": ("Heart", lambda w, h: heart(w, h * 0.95), (0, 0.06, 0.62, 0.4)),
    "tree": ("Christmas tree", tree, (0, -0.2, 0.6, 0.3)),
    "stocking": ("Stocking", stocking, (0.1, -0.12, 0.6, 0.36)),
    "mitten": ("Mitten", mitten, (0.08, 0.08, 0.5, 0.42)),
    "bell": ("Bell", bell, (0, -0.2, 0.6, 0.34)),
    "house": ("House", house, (0, -0.24, 0.62, 0.36)),
    "snowflake": ("Snowflake", snowflake_shape, (0, 0, 0.4, 0.3)),
    "gingerbread": ("Gingerbread person", gingerbread, (0, -0.02, 0.5, 0.26)),
    "scalloped": ("Scalloped circle", lambda w, h: scalloped(min(w, h), min(w, h)), (0, 0, 0.68, 0.52)),
}
# more drawn shapes: (what to call it, where words sit best)
MORE_DRAWN = {"evergreen": ("Evergreen tree", (0, -0.16, 0.6, 0.34)), "fir": ("Fir tree", (0, -0.18, 0.55, 0.32)),
              "snowman": ("Snowman", (0, -0.24, 0.56, 0.3)), "reindeer": ("Reindeer", (0, -0.24, 0.5, 0.3)),
              "angel": ("Angel", (0, -0.16, 0.4, 0.3)), "present": ("Present", (0, -0.16, 0.7, 0.4)),
              "santa_hat": ("Santa hat", (-0.08, -0.08, 0.5, 0.3))}
for _name, (_label, _box) in MORE_DRAWN.items():
    if _name in DRAWN:
        SHAPES[_name] = (_label, (lambda w, h, _n=_name: drawn(_n, w, h)), _box)


def shape_of(kind, size):
    """An ornament shape about `size` mm tall (wide shapes get their width from the shape)."""
    aspect = {"star": 1.0, "heart": 1.04, "tree": 0.82, "stocking": 0.8, "mitten": 0.78, "bell": 0.92, "house": 0.95,
              "gingerbread": 0.82, "bauble": 0.86}.get(kind, 1.0)
    w, h = size * (1.6 if kind in DRAWN else aspect), size      # a drawn shape keeps its own proportions: only its height is set
    _, make, box = SHAPES[kind]
    cs = make(w, h)
    bw, bh = size_of(cs)
    return cs, (box[0] * bw, box[1] * bh, box[2] * bw, box[3] * bh)


def fit_inside(text, shape, box, margin, biggest, lines=1):
    """The words made as big as they'll go inside the shape, keeping `margin` mm from every edge, with no line of letters
    taller than `biggest` mm. It starts at the shape's natural spot for words (`box`: centre x, y and size) and looks
    round it for the spot where the words can be biggest."""
    if text.is_empty():
        return text
    cx, cy, bw, bh = box
    text = centred(text)
    tw, th = size_of(text)
    inner = shape.offset(-margin, ROUND)
    if inner.is_empty():
        return text.scale((0.01, 0.01)).translate((cx, cy))
    most = biggest * lines / th                                   # no line taller than `biggest`
    sw, sh = size_of(shape)

    def fits(k, x, y):
        return (text.scale((k, k)).translate((x, y)) - inner).area() < 1e-3

    best = None
    for dx in np.linspace(-0.22, 0.22, 7):
        for dy in np.linspace(-0.22, 0.22, 7):
            x, y = cx + dx * sw, cy + dy * sh
            lo, hi = 0.0, most
            if fits(hi, x, y):
                lo = hi
            else:
                for _ in range(9):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if fits(mid, x, y) else (lo, mid)
            score = lo * (1 - 1.0 * math.hypot(dx, dy))           # as big as possible, but nearer the natural spot counts too
            if best is None or score > best[0]:
                best = (score, lo, x, y)
    _, k, x, y = best
    return text.scale((max(k, 1e-3),) * 2).translate((x, y))


def line_count(text):
    return max(1, len([ln for ln in str(text).replace("\r", "").split("\n") if ln.strip()]))


def words(text, font, letter_mm, curve=0, weight=0.0):
    cs = makers.stacked(text, font, letter_mm, letter_mm * 0.12)
    return curved(bolder(cs, weight), curve)


def designed(s):
    """Are the words to be set big-and-small (two lines or more, and the layout setting says so)?"""
    return line_count(s["text"]) > 1 and s.get("layout", "same") in ("first", "last")


def set_words(s, shape, box, margin, curve=0):
    """A flat piece's words, as big as they'll go inside its shape. Two lines or more are set one big and the rest
    small and neat when the layout setting says so; otherwise they are stacked plain. Empty if there are no words."""
    if designed(s):
        text = curved(makers.lockup(s["text"], s["font"], 20.0, s["layout"], s["weight"] * 20.0 / s["letter_mm"]), curve)
        if text.is_empty():
            return text
        return fit_inside(text, shape, box, margin, s["letter_mm"], size_of(text)[1] / 20.0)
    text = words(s["text"], s["font"], 20.0, curve, 0)
    if text.is_empty():
        return text
    return bolder(fit_inside(text, shape, box, margin + s["weight"], s["letter_mm"], line_count(s["text"])), s["weight"])


def hang(shape, how, hole_mm, top_gap=2.5):
    """A loop on top, a hole near the top inside the shape, or nothing."""
    if how == "loop":
        return makers.with_loop(shape, "top", hole_mm)
    if how == "hole":
        b = shape.bounds()
        cx = (b[0] + b[2]) / 2
        strip = shape ^ CS.square((hole_mm * 2, b[3] - b[1] + 2)).translate((cx - hole_mm, b[1] - 1))
        top = strip.bounds()[3] if not strip.is_empty() else b[3]
        return shape - CS.circle(hole_mm / 2, 64).translate((cx, top - top_gap - hole_mm / 2))
    return shape


def _inner_line(rim):
    """The inside edge of a raised rim, as a shape whose outline is that one line."""
    parts = sorted(rim.to_polygons(), key=lambda q: -abs(CS([q]).area()))
    return union(*[CS([q]) for q in parts[1:]]) if len(parts) > 1 else CS()


def flat_piece(made, s, output, base, letters, extra_note=None, rim=None):
    """The usual finish for a flat piece with words: 3D = base, letters raised (and a raised rim), laser = cut + engrave."""
    if output == "3d":
        made.add(s["base_slot"], makers.soft_extrude(base, s["base_t"], 0.0, makers.soft_under(base, letters, rim)), "base")
        made.add(s["letter_slot"], makers.soft_letters(letters, s["letters_t"], s["base_t"]), "letters")
        if rim is not None and not rim.is_empty():
            made.add(s.get("rim_slot", s["letter_slot"]), makers.soft_letters(rim, s["letters_t"], s["base_t"]), "rim")
    else:
        made.cut(base)
        how = s.get("letters", "engrave")
        if how == "layer":
            bw = size_of(base)[0]
            made.cut(letters.translate((bw / 2 + size_of(letters)[0] / 2 + 6, 0)))
            made.notes.append("Two layers: the shape, and the letters cut separately to glue on top.")
        else:
            made.cut(letters, "engrave" if how == "engrave" else "score")
        if rim is not None and not rim.is_empty():                 # the edge as one scored line
            made.cut(_inner_line(rim), "score")
    if extra_note:
        made.notes.append(extra_note)
    return made


LASER_LETTERS = only(CHOICE("letters", "Letters", "engrave", {"engrave": "Engrave", "score": "Score outline", "layer": "Cut as a second layer"}), "laser")
HANG = CHOICE("hang", "Hang it by", "loop", {"loop": "A loop on top", "hole": "A hole near the top", "none": "Nothing"})


# ----------------------------------------------------------------------------
# Name ornament in a shape
# ----------------------------------------------------------------------------
FINE_GAP, FINE_LINE = 1.3, 0.8                           # a fine second line inside a raised edge: its gap and width
FINE_SHAPES = ("circle", "bauble", "heart", "scalloped")  # the shapes plain enough for one
RIM_STYLE = makers.when(CHOICE("rim_style", "Edge style", "double", {"double": "With a fine line inside", "plain": "Plain"}), rim=[True])


def ornament(s, output):
    made = Made()
    shape, box = shape_of(s["shape"], s["size"])
    rim_w = s["rim_w"] if s["rim"] else 0.0
    line = None                                          # a second, finer line just inside the raised edge
    if s["rim"] and s["rim_style"] == "double":
        r = min(size_of(shape)) * (0.25 if s["shape"] == "bauble" else 0.15)      # round the main body only: not up a narrow neck
        whole = shape.offset(-(rim_w + FINE_GAP), ROUND)
        body = whole.offset(-r, ROUND).offset(r, ROUND)
        if s["shape"] in FINE_SHAPES and body.area() > whole.area() * 0.88:      # only on simple shapes: on a tree it would be a lump
            line = body - body.offset(-FINE_LINE, ROUND)
    inside = rim_w + (FINE_GAP + FINE_LINE if line is not None else 0.0)
    text = set_words(s, shape, box, inside + (3.2 if line is not None and designed(s) else 2.0), s["curve"])
    if text.is_empty():
        made.warnings.append("Type a name first.")
        return made
    base = hang(shape, s["hang"], s["hole_mm"], rim_w + 2.0)
    rim = (shape - shape.offset(-rim_w, ROUND)) if rim_w else None
    if line is not None:
        rim = union(rim, line)
    if text.bounds()[1] - 0.5 < shape.bounds()[1] or (text - shape.offset(-0.4, ROUND)).area() > 1:
        made.warnings.append("The words don't fit inside the shape. Make the ornament bigger or use fewer letters.")
    return flat_piece(made, s, output, base, text, rim=rim)


# ----------------------------------------------------------------------------
# Tags: gift, stocking, bag, pet and luggage tags
# ----------------------------------------------------------------------------
def bone(w, h):
    knob = h * 0.32
    bar = CS.square((w - 2.4 * knob, h * 0.56), True)
    ends = [CS.circle(knob, 64).translate((sx * (w / 2 - knob), sy * (h / 2 - knob))) for sx in (-1, 1) for sy in (-1, 1)]
    return soft(union(bar, *ends), h * 0.04)


TAG_SHAPES = {"luggage": "Luggage tag", "rounded": "Rounded rectangle", "bone": "Dog bone (pet tag)", "circle": "Circle",
              "heart": "Heart", "star": "Star", "scalloped": "Scalloped", "banner": "Banner"}


def tag_shape(kind, w, h):
    if kind == "luggage":
        return makers.tag(w, h)
    if kind == "rounded":
        return rounded_rect(w, h, min(w, h) * 0.2)
    if kind == "bone":
        return bone(w, h)
    if kind == "circle":
        return circle(min(w, h))
    if kind == "heart":
        return heart(w, h)
    if kind == "star":
        return star(w, h, 5, 0.52)
    if kind == "scalloped":
        return scalloped(w, h)
    if kind == "banner":
        notch = h * 0.3
        return poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2 - notch, 0), (w / 2, h / 2), (-w / 2, h / 2), (-w / 2 + notch, 0)])
    return rounded_rect(w, h, 3)


def left_hole_spot(shape, hole_mm, wall=2.5):
    """Where a hanging hole goes on the left of a tag: as far left as it can be while staying wholly inside the tag with
    `wall` mm of tag round it (a heart's edge curves in, so the hole moves in with it)."""
    b = shape.bounds()
    cy = (b[1] + b[3]) / 2
    r = hole_mm / 2 + wall
    x = b[0] + r
    while x < (b[0] + b[2]) / 2:
        if (CS.circle(r, 48).translate((x, cy)) - shape).area() < 0.01:
            return x, cy
        x += 0.5
    return (b[0] + b[2]) / 2, cy


def tags(s, output):
    made = Made()
    w, h = s["width"], s["height"]
    shape = tag_shape(s["shape"], w, h)
    hole_side = s["hole"]
    if not str(s["text"]).strip():
        made.warnings.append("Type the words for the tag first.")
        return made
    bw, bh = size_of(shape)
    room_left = (s["hole_mm"] + 5) if hole_side == "left" else 0.0
    room_top = (s["hole_mm"] + 5) if hole_side == "top" else 0.0
    box = (room_left / 2, -room_top / 2, (bw - room_left) * 0.78, (bh - room_top) * 0.7)
    if s["shape"] in ("star", "heart"):
        box = (0, -bh * 0.05, bw * 0.5, bh * 0.36)
    keep_clear = shape
    b0 = shape.bounds()
    if hole_side == "left":                                       # the words keep clear of the hole
        hx, hy = left_hole_spot(shape, s["hole_mm"])
        keep_clear = shape - CS.circle(s["hole_mm"] / 2 + 3, 64).translate((hx, hy))
    elif hole_side == "top":
        keep_clear = shape - CS.square((b0[2] - b0[0] + 2, s["hole_mm"] + 5)).translate((b0[0] - 1, b0[3] - s["hole_mm"] - 4))
    rim_w = 1.6 if s["rim"] else 0.0
    text = set_words(s, keep_clear, box, 2.5 + rim_w, s["curve"])
    if text.is_empty():
        made.warnings.append("Type the words for the tag first.")
        return made
    b = shape.bounds()
    if hole_side == "left":
        hx, hy = left_hole_spot(shape, s["hole_mm"])
        base = shape - CS.circle(s["hole_mm"] / 2, 64).translate((hx, hy))
    elif hole_side == "top":
        base = hang(shape, "hole", s["hole_mm"])
    elif hole_side == "loop":
        base = makers.with_loop(shape, "top", s["hole_mm"])
    else:
        base = shape
    if (text - shape.offset(-0.4, ROUND)).area() > 1:
        made.warnings.append("The words don't fit on the tag. Make it bigger or use fewer letters.")
    rim = (shape - shape.offset(-rim_w, ROUND)) ^ base if rim_w else None
    return flat_piece(made, s, output, base, text, rim=rim)


# ----------------------------------------------------------------------------
# Coasters
# ----------------------------------------------------------------------------
COASTER_SHAPES = {"round": "Round", "square": "Rounded square", "hexagon": "Hexagon", "scalloped": "Scalloped", "heart": "Heart"}


def coaster_shape(kind, d):
    if kind == "square":
        return rounded_rect(d, d, d * 0.12)
    if kind == "hexagon":
        return soft(CS.circle(d / 2, 6), d * 0.03)
    if kind == "scalloped":
        return scalloped(d, d)
    if kind == "heart":
        return heart(d * 1.05, d * 0.95)
    return circle(d)


def coaster(s, output):
    made = Made()
    d = s["size"]
    shape = coaster_shape(s["shape"], d)
    lip = s["lip_w"] if s["lip"] else 0.0
    neat = designed(s)                                   # one line big, the rest small
    text = makers.lockup(s["text"], s["font"], 20.0, s["layout"], s["weight"] * 20.0 / s["letter_mm"]) if neat else words(s["text"], s["font"], 20.0, 0, 0)
    pic = makers.picture(s["picture"], d * 0.28) if s["picture"] != "none" else CS()
    if text.is_empty() and pic.is_empty():
        made.warnings.append("Type some words or pick a little picture.")
        return made
    design = text
    if not pic.is_empty():
        if text.is_empty():
            design = pic
        else:
            tb, pb = text.bounds(), pic.bounds()
            design = centred(union(text, pic.translate((0, tb[3] + d * 0.05 - pb[1]))))
    if neat:
        design = fit_inside(design, shape, (0, 0, d * 0.7, d * 0.62), lip + 5.0, s["letter_mm"], size_of(design)[1] / 20.0)
    else:
        lines = line_count(s["text"]) + (1.6 if not pic.is_empty() else 0)
        design = bolder(fit_inside(design, shape, (0, 0, d * 0.7, d * 0.62), lip + 3.0 + s["weight"], s["letter_mm"], lines), s["weight"])
    if output == "3d":
        made.add(s["base_slot"], makers.soft_extrude(shape, s["base_t"], 0.0, 0.0 if lip > 0 or design.is_empty() else makers.soft_under(shape, design)), "coaster")
        if lip:
            made.add(s["lip_slot"], makers.soft_letters(shape - shape.offset(-lip, ROUND), s["lip_h"], s["base_t"]), "lip")
        if s["style"] == "raised":
            made.add(s["letter_slot"], makers.soft_letters(design, s["letters_t"], s["base_t"]), "design")
        else:                                            # inlaid: the design printed in its colour, flush with the top
            made.solids[0] = (s["base_slot"], extrude(shape, s["base_t"]) - extrude(design, s["letters_t"] + 1, s["base_t"] - s["letters_t"]), "coaster")
            made.add(s["letter_slot"], extrude(design, s["letters_t"], s["base_t"] - s["letters_t"]), "design")
        made.notes.append("Tip: a felt or cork circle stuck underneath stops it sliding and scratching.")
    else:
        made.cut(shape)
        made.cut(design, "engrave")
        if lip:
            made.cut(shape.offset(-lip, ROUND), "score")
        made.notes.append("Seal wooden coasters with a food-safe finish so drinks don't stain them.")
    return made


# ----------------------------------------------------------------------------
# Magnets
# ----------------------------------------------------------------------------
MAGNET_SHAPES = {"outline": "Follows the letters", "circle": "Circle", "heart": "Heart", "star": "Star", "rounded": "Rounded rectangle",
                 "house": "House", "tree": "Christmas tree"}


def magnet(s, output):
    made = Made()
    text = words(s["text"], s["font"], s["letter_mm"], s["curve"], s["weight"])
    if text.is_empty():
        made.warnings.append("Type a name first.")
        return made
    if s["shape"] == "outline":
        base = blob(text, s["border"], straight=not s["curve"])
    elif s["shape"] in ("house", "tree"):
        tw, th = size_of(text)
        base, box = shape_of(s["shape"], max(tw * 1.6, th * 2.6) + 2 * s["border"])
        text = fit_inside(text, base, box, s["border"] * 0.6, s["letter_mm"], line_count(s["text"]))
    else:
        base = makers.backing(s["shape"], text, s["border"])
    md, mt = s["magnet_d"], s["magnet_t"]
    gap = 0.15
    pocket = CS.circle(md / 2 + gap, 64)
    inner = base.offset(-1.6, ROUND)
    if (pocket - inner).area() > 0.5:
        made.warnings.append("The magnet is too big for this shape. Make the shape bigger or use a smaller magnet.")
    if output == "3d":
        t = max(s["base_t"], mt + 0.2 + 1.0)
        if t > s["base_t"]:
            made.notes.append(f"The back is {t:g} mm thick so the magnet pocket has a solid face over it.")
        body = makers.soft_extrude(base, t, 0.0, makers.soft_under(base, text)) - extrude(pocket, mt + 0.2 + 0.01, -0.01)
        made.add(s["base_slot"], body, "magnet back")
        made.add(s["letter_slot"], makers.soft_letters(text, s["letters_t"], t), "letters")
        made.notes.append(f"Print it as it sits, pocket down. Push a {md:g} x {mt:g} mm magnet into the pocket underneath, with a dot of glue.")
    else:
        made.cut(base)
        made.cut(text, "engrave")
        made.cut(base.translate((size_of(base)[0] + 8, 0)))
        made.cut(pocket.translate((size_of(base)[0] + 8, 0)))
        made.notes.append(f"Two layers: the front, and a back with a hole for a {md:g} mm magnet. Glue them together with the magnet in the hole "
                          "(use a back layer as thick as the magnet).")
    return made


# ----------------------------------------------------------------------------
# Family names crossword
# ----------------------------------------------------------------------------
def clean_names(text, most=16):
    out = []
    for ln in str(text).replace("\r", "").replace(",", "\n").split("\n"):
        word = "".join(ch for ch in ln.upper() if ch.isalpha())
        if word and word not in out:
            out.append(word)
    return out[:most]


def crossword_layout(names, tries=60):
    """Lay names out crossing each other like a crossword. Returns ({(row, col): letter}, [(name, row, col, down)], [names
    that wouldn't fit]). Words only touch where they cross. Many orders are tried and the one that fits the most names,
    packed most neatly, is kept; the same names always give the same layout."""
    if not names:
        return {}, [], []
    rng = random.Random(len(names) * 7919 + sum(map(ord, "".join(names))))
    orders = [sorted(names, key=lambda n: (-len(n), names.index(n))), list(names)]
    for _ in range(tries):
        o = list(names)
        rng.shuffle(o)
        orders.append(o)
    best = None
    for order in orders:
        grid, placed, left = _crossword_try(order)
        rows = [q[0] for q in grid]
        cols = [q[1] for q in grid]
        h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
        score = (len(left), max(h, w), h * w)
        if best is None or score < best[0]:
            best = (score, grid, placed, left)
    _, grid, placed, left = best
    r0 = min(q[0] for q in grid)
    c0 = min(q[1] for q in grid)
    grid = {(r - r0, c - c0): ch for (r, c), ch in grid.items()}
    placed = [(n, r - r0, c - c0, d) for n, r, c, d in placed]
    return grid, placed, left


def _crossword_try(order):
    grid, placed = {}, []
    first = order[0]
    for i, ch in enumerate(first):
        grid[(0, i)] = ch
    placed.append((first, 0, 0, False))
    waiting = order[1:]

    def can_place(word, r, c, down):
        crossings = 0
        for i, ch in enumerate(word):
            rr, cc = (r + i, c) if down else (r, c + i)
            here = grid.get((rr, cc))
            if here is not None:
                if here != ch:
                    return -1
                crossings += 1
                continue
            sides = ((rr, cc - 1), (rr, cc + 1)) if down else ((rr - 1, cc), (rr + 1, cc))
            if any(sd in grid for sd in sides):
                return -1
        before = (r - 1, c) if down else (r, c - 1)
        after = (r + len(word), c) if down else (r, c + len(word))
        if before in grid or after in grid:
            return -1
        return crossings

    def spread_after(word, r, c, down):
        cells = list(grid) + [((r + i, c) if down else (r, c + i)) for i in range(len(word))]
        rows = [q[0] for q in cells]
        cols = [q[1] for q in cells]
        h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
        return max(h, w) * 10 + h * w / 10                       # keep it square-ish and compact

    progress = True
    while waiting and progress:
        progress = False
        for word in list(waiting):
            best = None
            for (r0, c0), ch in list(grid.items()):
                for i, wc in enumerate(word):
                    if wc != ch:
                        continue
                    for down in (True, False):
                        r, c = (r0 - i, c0) if down else (r0, c0 - i)
                        n = can_place(word, r, c, down)
                        if n < 1:
                            continue
                        score = (-n, spread_after(word, r, c, down))
                        if best is None or score < best[0]:
                            best = (score, r, c, down)
            if best is not None:
                _, r, c, down = best
                for i, ch in enumerate(word):
                    grid[(r + i, c) if down else (r, c + i)] = ch
                placed.append((word, r, c, down))
                waiting.remove(word)
                progress = True
    return grid, placed, waiting


def family_crossword(s, output):
    made = Made()
    names = clean_names(s["text"])
    if not names:
        made.warnings.append("Type the names, one per line.")
        return made
    grid, placed, left_out = crossword_layout(names)
    if left_out:
        made.warnings.append("These names don't share a letter with the others, so they couldn't cross: " + ", ".join(n.title() for n in left_out)
                             + ". Add a name that links them, or leave them off.")
    cell, gap = s["cell"], max(0.6, s["cell"] * 0.06)
    highlight = set()
    if s["highlight"] == "first" and placed:
        word = next((p for p in placed if p[0] == names[0]), placed[0])
        name, r, c, down = word
        highlight = {(r + i, c) if down else (r, c + i) for i in range(len(name))}
    squares, letters, special = [], [], []
    for (r, c), ch in grid.items():
        x, y = c * cell, -r * cell
        squares.append(CS.square((cell, cell), True).translate((x, y)))
        glyph = text2d.text_shape(ch, s["font"], cell * 0.62)
        if not glyph.is_empty():
            glyph = centred(glyph).translate((x, y))
            (special if (r, c) in highlight else letters).append(glyph)
    tiles = union(*squares)
    frame = soft(tiles.offset(s["border"], ROUND, circular_segments=48), min(2.0, s["border"]))
    if s["hang"] == "loop":
        base = makers.with_loop(frame, "top", s["hole_mm"])
    elif s["hang"] == "hole":                                 # on its own tab, so it never cuts a square
        base = makers.hole_at(frame, "top", s["hole_mm"], 2.5)
    else:
        base = frame
    caps = union(*[sq.offset(-gap / 2, ROUND) for sq in squares])
    letters_cs, special_cs = union(*letters), union(*special)
    if output == "3d":
        made.add(s["base_slot"], makers.soft_extrude(base, s["base_t"], 0.0, makers.soft_under(base, caps)), "frame")
        made.add(s["tile_slot"], makers.soft_extrude(caps, s["tile_t"], s["base_t"], makers.soft_under(caps, letters_cs, special_cs, soft=0.6)), "tiles")
        top = s["base_t"] + s["tile_t"]
        made.add(s["letter_slot"], makers.soft_extrude(letters_cs, s["letters_t"], top, 0.4), "letters")
        made.add(s["highlight_slot"], makers.soft_extrude(special_cs, s["letters_t"], top, 0.4), "first name")
    else:
        made.cut(base)
        for sq in squares:
            made.cut(sq.offset(-gap / 2, ROUND), "score")
        made.cut(union(letters_cs, special_cs), "engrave")
    made.notes.append(f"{len(placed)} name{'s' if len(placed) != 1 else ''} crossing, {len(grid)} squares.")
    return made


# ----------------------------------------------------------------------------
# Family tree ornament: names in rows on a tree, a star on top
# ----------------------------------------------------------------------------
def name_rows(lengths, aspect=0.8, height=14.0):
    """How to share names into rows for a tree made of names. `lengths` are the names' widths (shortest first). Row i
    takes a growing share (1, 2, 3... parts), so short names sit alone near the top and longer rows lower down; the
    number of rows is the one whose block of names comes closest to `aspect` (width over height), like a real tree.
    Returns lists of indexes into `lengths`."""
    n = len(lengths)
    best = None
    for r in range(min(2, n), n + 1):
        rows, i, total, shares = [], 0, sum(lengths), r * (r + 1) / 2
        for row in range(r):
            want, got, cur = total * (row + 1) / shares, 0.0, []
            while i < n and (not cur or got + lengths[i] / 2 <= want) and n - i > r - row - 1 - (0 if cur else -1) - 1:
                cur.append(i)
                got += lengths[i]
                i += 1
            if not cur and i < n:
                cur.append(i)
                i += 1
            rows.append(cur)
        rows = [q for q in rows if q]
        if i < n:
            rows[-1].extend(range(i, n))
        rows.sort(key=lambda q: sum(lengths[j] for j in q) + 8.0 * (len(q) - 1))   # the widest row at the bottom
        widths = [sum(lengths[j] for j in q) + 8.0 * (len(q) - 1) for q in rows]
        m = len(rows)
        bottom = max(widths)
        tall = 0.0
        for k, w in enumerate(widths):
            want = bottom * (0.34 + 0.66 * k / (m - 1)) if m > 1 else bottom
            tall += height * min(max(want / w, 0.6), 1.7) * 1.16
        score = abs(math.log((bottom / tall) / aspect))
        if best is None or score < best[0] - 1e-9:
            best = (score, rows)
    return best[1]


def names_tree(s, output, names):
    """The names themselves make the tree: each row is scaled so its ends follow the sides of a tree, a sticker-style
    outline behind holds every letter, a trunk below (with a year if you like) and a star on top if asked for."""
    made = Made()
    L = 10.0
    shapes = []
    for nm in sorted(names, key=len):
        q, _ = text2d.joined(nm, s["script_font"], L, dots="join", bar="never")
        if not q.is_empty():
            shapes.append(centred(q))
    lines = []
    for row in name_rows([size_of(q)[0] for q in shapes], 0.8, float(np.median([size_of(q)[1] for q in shapes]))) if shapes else []:
        parts, x = [], 0.0
        for k, j in enumerate(row):
            w, _ = size_of(shapes[j])
            if k:                                             # a little dot between two names on one row
                parts.append(CS.circle(L * 0.1, 24).translate((x - L * 0.4, 0)))
            parts.append(shapes[j].translate((x + w / 2, 0)))
            x += w + L * 0.8
        lines.append(centred(union(*parts)))
    if not lines:
        made.warnings.append("Type the names, one per line.")
        return made
    n = len(lines)
    # each row's width follows the tree's sides; its letters are kept within a sensible range of each other
    widths = [size_of(ln)[0] for ln in lines]
    bottom = max(widths)
    ks = []
    for i in range(n):
        want = bottom * (0.34 + 0.66 * i / (n - 1)) if n > 1 else bottom
        ks.append(min(max(want / widths[i], 0.6), 1.7))
    for i in range(n - 2, -1, -1):                            # each row at most 87% as wide as the one below it
        ks[i] = min(ks[i], ks[i + 1] * widths[i + 1] * 0.87 / widths[i])
    scaled = [ln.scale((k, k)) for ln, k in zip(lines, ks)]
    heights = [size_of(q)[1] for q in scaled]
    gap = 0.2 * float(np.median(heights))
    block, y = [], 0.0
    for q in scaled:
        b = q.bounds()
        block.append(q.translate((0, y - b[3])))              # each row hangs below the one above
        y -= (b[3] - b[1]) + gap
    # size the block so the whole tree (star and trunk included) is the height asked for
    star_on = bool(s["star"])
    trunk_share, star_share = 0.12, (0.15 if star_on else 0.0)
    border = 3.0
    raw_h = -y - gap
    k = max(0.05, (s["size"] * (1 - trunk_share - star_share) - 2 * border) / raw_h)
    k = min(k, (s["size"] * 0.95 - 2 * border) / max(size_of(q)[0] for q in block))   # never wider than it is tall
    rows_cs = [centred_x(q.scale((k, k))) for q in block]
    rows_cs = [bolder(q, s["weight"]) for q in rows_cs]
    every = union(*rows_cs)
    eb = every.bounds()
    top, bottom_y = eb[3], eb[1]
    # the outline behind: 3 mm round every letter, inside corners rounded, and a hidden strip down the middle so it is
    # always one piece
    spine = CS.square((min(8.0, size_of(every)[0] * 0.2), top - bottom_y)).translate((-min(8.0, size_of(every)[0] * 0.2) / 2, bottom_y))
    close = 4.0
    back = union(every, spine).offset(border + close, ROUND, circular_segments=64).offset(-close, ROUND, circular_segments=64)
    back_b = back.bounds()
    trunk_h = s["size"] * trunk_share
    trunk_w = max(size_of(every)[0] * 0.24, 9.0)
    if str(s.get("trunk_text", "")).strip():                  # room for a year at least 5 mm tall, 1.5 mm in from each side
        yw, yh = size_of(text2d.text_shape(str(s["trunk_text"]).strip()[:8], s["script_font"], 10.0))
        trunk_w = max(trunk_w, 5.5 * yw / max(yh, 1e-6) + 3.0)
        trunk_h = max(trunk_h, 8.0)
    trunk = rounded_rect(trunk_w, trunk_h + border * 2, min(3.0, trunk_w * 0.2)).translate((0, back_b[1] - trunk_h / 2 + border))
    shape = union(back, trunk)
    year = CS()
    if str(s.get("trunk_text", "")).strip():
        yt = centred(text2d.text_shape(str(s["trunk_text"]).strip()[:8], s["script_font"], 10.0))
        if not yt.is_empty():
            tw, th = size_of(yt)
            kk = min((trunk_w - 3.0) / tw, (trunk_h - 2.0) / th, 6.0 / th)
            year = bolder(yt.scale((kk, kk)).translate((0, back_b[1] - trunk_h / 2 + border * 0.2)), s["weight"])
    st = CS()
    if star_on:
        sh = s["size"] * star_share
        st = star(sh * 1.05, sh, 5, 0.5).translate((0, back_b[3] - border * 0.6 + sh * 0.45))
        shape = union(shape, st.offset(border * 0.8, ROUND, circular_segments=48))
    base = makers.with_loop(shape, "top", s["hole_mm"]) if s["hang"] == "loop" else hang(shape, s["hang"], s["hole_mm"])
    small = min(size_of(q)[1] for q in rows_cs) * 0.7         # (a row's height includes tall and hanging letters)
    if small < 5.0:
        made.warnings.append("Some names come out very small (under about 5 mm tall), so they may not print clearly. Make the tree taller, or use fewer names (a keychain suits 3 or 4).")
    two = s.get("two_colours", True)
    first = union(*rows_cs[0::2], year)
    second = union(*rows_cs[1::2]) if two and n > 1 else CS()
    if not two:
        first = union(first, *rows_cs[1::2])
    letters = union(first, second)
    if output == "3d":
        top_cs = union(letters, st)
        made.add(s["outline_slot"], makers.soft_extrude(base, s["base_t"], 0.0, makers.soft_under(base, top_cs)), "base")
        made.add(s["names_slot"], makers.soft_letters(first, s["letters_t"], s["base_t"]), "letters")
        if not second.is_empty():
            made.add(s["name2_slot"], makers.soft_letters(second, s["letters_t"], s["base_t"]), "letters, second colour")
        if not st.is_empty():
            made.add(s["gold_slot"], makers.soft_letters(st, s["letters_t"], s["base_t"]), "star")
        made.notes.append("Print it flat. The names" + (" (two colours, row by row)" if not second.is_empty() else "")
                          + (" and the star" if star_on else "") + " stand on top: change filament at the layer where they start.")
    else:
        made.cut(base)
        how = s.get("letters", "engrave")
        cut = union(letters, st)
        if how == "layer":
            made.cut(cut.translate((size_of(base)[0] / 2 + size_of(cut)[0] / 2 + 6, 0)))
            made.notes.append("Two layers: the green tree, and the names cut separately to glue on top.")
        else:
            made.cut(cut, "engrave" if how == "engrave" else "score")
    made.notes.append(f"{len(names)} name{'s' if len(names) != 1 else ''} in {n} row{'s' if n != 1 else ''}.")
    return made


def centred_x(cs):
    b = cs.bounds()
    return cs.translate((-(b[0] + b[2]) / 2, 0))


def family_tree(s, output):
    made = Made()
    names = [ln.strip() for ln in str(s["text"]).replace("\r", "").replace(",", "\n").split("\n") if ln.strip()][:21]
    if not names:
        made.warnings.append("Type the names, one per line.")
        return made
    if s["tree"] == "names":
        return names_tree(s, output, names)
    by_size = sorted(names, key=len)
    rows, i, per = [], 0, 1
    while i < len(by_size):                                   # 1 name on top, then 2, then 3...: the shape of a tree
        rows.append(by_size[i:i + per])
        i += per
        per += 1
    letter = 10.0
    lines = []
    for row in rows:
        shapes = [centred(text2d.text_shape(n, s["font"], letter)) for n in row]
        shapes = [q for q in shapes if not q.is_empty()]
        x, parts = 0.0, []
        for k, q in enumerate(shapes):
            w, _ = size_of(q)
            if k:                                             # a little dot between two names
                parts.append(CS.circle(letter * 0.09, 24).translate((x - letter * 0.375, 0)))
            parts.append(q.translate((x + w / 2, 0)))
            x += w + letter * 0.75
        lines.append(centred(union(*parts)))
    block, y = [], 0.0
    for ln in lines:
        _, h = size_of(ln)
        block.append(ln.translate((0, y - h / 2)))
        y -= h + letter * 0.7
    text = centred(union(*block))
    height = s["size"]
    kind = s["tree"] if s["tree"] in DRAWN else None
    if kind:
        # an evergreen as it grows in the woods (the rows of names make a pyramid that fills its wide lower half)
        shape = drawn(kind, height * 1.4, height)
        body, w = shape, size_of(shape)[0]
        top_y, mid_y = shape.bounds()[3] - height * 0.05, -height * 0.14
    else:
        # a plain tree with three sweeping tiers and a trunk
        w = height * 0.95
        top, t1, u1, t2, u2, t3 = (0.0, 0.42), (0.21, 0.19), (0.17, 0.18), (0.36, -0.05), (0.31, -0.06), (0.5, -0.3)
        right = (bend(top, (0.08, 0.3), t1) + bend(t1, (0.19, 0.17), u1) + bend(u1, (0.25, 0.05), t2) + bend(t2, (0.34, -0.07), u2)
                 + bend(u2, (0.4, -0.2), t3) + bend(t3, (0.25, -0.34), (0.0, -0.33)) + [(0.0, -0.33)])
        body = both_sides([(x * w, y * height) for x, y in right])
        body = body.offset(-height * 0.018, ROUND, circular_segments=48).offset(height * 0.018, ROUND, circular_segments=48)
        trunk = rounded_rect(height * 0.14, height * 0.16, height * 0.015).translate((0, -height * 0.37))
        shape = union(body, trunk)
        top_y, mid_y = height * 0.42, -height * 0.1
    st = CS()
    if s["star"]:
        st = star(height * 0.22, height * 0.22, 5, 0.48).translate((0, top_y))
        shape = union(shape, st)
    text = bolder(fit_inside(text, body, (0, mid_y, w * 0.7, height * 0.42), 3.0 + s["weight"], s["letter_mm"],
                             size_of(text)[1] / letter), s["weight"])
    base = makers.with_loop(shape, "top", s["hole_mm"]) if s["hang"] == "loop" else hang(shape, s["hang"], s["hole_mm"])
    if size_of(text)[1] / len(rows) < 3.2:
        made.warnings.append("With this many names the letters are very small. Make the tree taller.")
    flat_piece(made, s, output, base, text)
    if not st.is_empty():
        top = st.offset(-1.2, ROUND)
        if output == "3d":
            made.add(s["star_slot"], makers.soft_letters(top, s["letters_t"], s["base_t"]), "star")
        else:
            made.cut(top, "score")
    return made


# ----------------------------------------------------------------------------
# Snowflake maker: every number makes a different six-armed snowflake
# ----------------------------------------------------------------------------
def bar(x0, y0, x1, y1, w):
    """A rounded bar from one point to another, w mm thick."""
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-6:
        return CS.circle(w / 2, 24).translate((x0, y0))
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return CS.square((length, w), True).offset(0, ROUND).rotate(angle).translate(((x0 + x1) / 2, (y0 + y1) / 2)) \
        .offset(w * 0.0, ROUND)


def snowflake(size, seed, w, centre_d=0.0):
    """A six-armed snowflake `size` mm across. Each `seed` gives a different one; arms are at least `w` mm thick."""
    rng = random.Random(int(seed) * 104729 + 17)
    R = size / 2
    parts = [bar(0, 0, 0, R - w / 2, w), CS.circle(w / 2, 24).translate((0, R - w / 2))]
    for _ in range(rng.randint(2, 4)):
        t = rng.uniform(0.3, 0.82)
        length = R * (1 - t) * rng.uniform(0.35, 0.75)
        y = R * t
        for side in (-1, 1):
            ex, ey = side * length * math.sin(math.radians(60)), y + length * math.cos(math.radians(60))
            parts.append(bar(0, y, ex, ey, w * rng.choice((0.8, 1.0))))
            if rng.random() < 0.3:                            # a little bud at the end of the branch
                parts.append(CS.circle(w * 0.75, 32).translate((ex, ey)))
    tip = rng.choice(("none", "diamond", "fork", "ball"))
    if tip == "diamond":
        d = w * 1.6
        parts.append(poly([(0, R - w * 0.5 - 2.6 * d), (d, R - w * 0.5 - 1.6 * d), (0, R - w * 0.5 - 0.6 * d), (-d, R - w * 0.5 - 1.6 * d)]))
    elif tip == "fork":
        for side in (-1, 1):
            parts.append(bar(0, R * 0.86, side * R * 0.1, R * 0.98, w * 0.8))
    elif tip == "ball":
        parts.append(CS.circle(w * 0.9, 32).translate((0, R - w * 0.9)))
    if rng.random() < 0.5:                                    # an inner ring of little hexagon edges
        rr = R * rng.uniform(0.28, 0.42)
        a, b = (0, rr), (rr * math.sin(math.radians(60)), rr * math.cos(math.radians(60)))
        parts.append(bar(a[0], a[1], b[0], b[1], w * 0.8))
    arm = union(*parts)
    flake = union(*[arm.rotate(60 * k) for k in range(6)], CS.circle(max(w * 1.6, R * 0.12), 6).rotate(30))
    if centre_d:
        flake = union(flake, CS.circle(centre_d / 2, 96))
    return soft(flake, w * 0.2)


def snowflake_maker(s, output):
    made = Made()
    w = s["arm_w"]
    text = words(s["text"], s["font"], 20.0) if s["text"].strip() else CS()
    centre = s["size"] * s["centre"] / 100 if not text.is_empty() else 0.0
    flake = snowflake(s["size"], s["seed"], w, centre)
    if not text.is_empty():
        disc = circle(centre)
        text = bolder(fit_inside(text, disc, (0, 0, centre * 0.8, centre * 0.6), 1.6 + s["weight"], s["letter_mm"], line_count(s["text"])),
                      s["weight"])
    base = makers.with_loop(flake, "top", s["hole_mm"]) if s["hang"] == "loop" else flake
    if output == "3d":
        made.add(s["base_slot"], makers.soft_extrude(base, s["base_t"], 0.0, makers.soft_under(base, text, soft=0.6)), "snowflake")
        if not text.is_empty():
            made.add(s["letter_slot"], makers.soft_letters(text, s["letters_t"], s["base_t"]), "name")
    else:
        made.cut(base)
        if not text.is_empty():
            made.cut(text, "engrave")
    made.notes.append(f"Snowflake number {int(s['seed'])}. Change the number for a different snowflake.")
    return made


# ----------------------------------------------------------------------------
# Layered ornaments: a split monogram, or an initial with a name across it, in two or three layers
# ----------------------------------------------------------------------------
LAYER_SHAPES = {"circle": "Circle", "scalloped": "Scalloped circle", "heart": "Heart", "bauble": "Bauble", "star": "Star", "none": "No back"}


def layered(s, output):
    made = Made()
    size = s["size"]
    initial = (str(s["initial"]).strip() or "M")[:1].upper()
    back = CS()
    if s["shape"] != "none":
        back, _ = shape_of(s["shape"], size)
    letter = centred(text2d.text_shape(initial, s["letter_font"], size * 0.62))
    if letter.is_empty():
        made.warnings.append("Type an initial.")
        return made
    if not back.is_empty():                                   # the letter fits inside the back with room to spare
        inner = back.offset(-s["border"] - 2, ROUND)
        k = 1.0
        while (letter.scale((k, k)) - inner).area() > 1e-3 and k > 0.2:
            k *= 0.95
        letter = letter.scale((k, k))
        if s["shape"] == "bauble":
            letter = letter.translate((0, -size * 0.07))
    lw, lh = size_of(letter)
    lc = letter.bounds()
    mid_y = (lc[1] + lc[3]) / 2
    name = words(s["text"], s["name_font"], 20.0)
    if s["style"] == "split":
        band_h = lh * s["band"] / 100
        band_w = max(lw * 1.08, size_of(back)[0] * 0.9 if not back.is_empty() else lw * 1.2)
        band = rounded_rect(band_w, band_h, band_h * 0.18).translate(((lc[0] + lc[2]) / 2, mid_y))
        if not back.is_empty():
            band = band ^ back.offset(-s["border"], ROUND)
        middle = letter - band.offset(s["border"] * 0.5, ROUND)       # the letter with a gap where the band crosses it
        name = fit_inside(name, band, ((lc[0] + lc[2]) / 2, mid_y, size_of(band)[0] * 0.85, band_h * 0.7), 1.2, band_h * 0.6, line_count(s["text"])) \
            if not name.is_empty() else CS()
        top = (band - name) if s["name_style"] == "cut" else band
        layers = [(back, s["back_slot"], "back"), (middle, s["letter_slot"], "initial"), (top, s["band_slot"], "band")]
        words_on_top = name if s["name_style"] != "cut" else CS()
    else:                                                     # the name across the initial, on a smooth outline
        if name.is_empty():
            made.warnings.append("Type a name.")
            return made
        name = fit_inside(name, letter.offset(lw, ROUND), ((lc[0] + lc[2]) / 2, mid_y - lh * s["name_lift"] / 100, lw * 1.25, lh * 0.45), 0,
                          lh * 0.3, line_count(s["text"]))
        outline = blob(name, s["border"])
        layers = [(back, s["back_slot"], "back"), (letter, s["letter_slot"], "initial"), (outline, s["band_slot"], "name outline")]
        words_on_top = name
    layers = [(cs, slot, nm) for cs, slot, nm in layers if not cs.is_empty()]
    hold = union(*[cs for cs, _, _ in layers])
    if s["hang"] != "none" and layers:
        hung = makers.with_loop(hold, "top", s["hole_mm"]) if s["hang"] == "loop" else hang(hold, "hole", s["hole_mm"])
        extra = hung - hold                                   # the loop joins the bottom layer
        hole = hold - hung
        cs0, slot0, nm0 = layers[0]
        layers[0] = (union(cs0, extra) - hole, slot0, nm0)
        layers = [layers[0]] + [(cs - hole, slot, nm) for cs, slot, nm in layers[1:]]
    if output == "3d":
        z = 0.0
        for cs, slot, nm in layers:
            made.add(slot, extrude(cs, s["layer_t"], z), nm)
            z += s["layer_t"]
        if not words_on_top.is_empty():
            made.add(s["name_slot"], makers.soft_letters(words_on_top, s["letters_t"], z), "name")
    else:
        x = 0.0
        for i, (cs, slot, nm) in enumerate(layers):
            w = size_of(cs)[0]
            if i:
                x += prev_w / 2 + w / 2 + 6
            made.cut(cs.translate((x, 0)))
            if i == len(layers) - 1 and not words_on_top.is_empty():
                made.cut(words_on_top.translate((x, 0)), "engrave")
            prev_w = w
        made.notes.append(f"{len(layers)} layers side by side, back first. Cut each from a different colour and glue them in order.")
    return made


# ----------------------------------------------------------------------------
# Geometric ornaments (3D only): faceted baubles that print in two halves without supports
# ----------------------------------------------------------------------------
GEO_SHAPES = {"faceted": "Faceted ball", "diamond": "Diamond", "star": "Star bauble", "twist": "Twisted bauble", "drop": "Drop"}


def geometric(s, output):
    made = Made()
    d, n = s["size"], int(s["facets"])
    M = manifold3d.Manifold
    if s["shape"] == "faceted":
        body = M.sphere(d / 2, n)
    elif s["shape"] == "diamond":
        body = M.cylinder(d * 0.45, d / 2, 0.0, n).translate((0, 0, 0)) + M.cylinder(d * 0.55, 0.0, d / 2, n).translate((0, 0, -d * 0.55))
        body = body.translate((0, 0, d * 0.05))
    elif s["shape"] == "star":
        pts = []
        for i in range(n * 2):
            r = d / 2 if i % 2 == 0 else d * 0.3
            a = math.pi * i / n
            pts.append((r * math.cos(a), r * math.sin(a)))
        cs = poly(pts)
        half = cs.extrude(d * 0.22, scale_top=(0.25, 0.25))
        body = half + half.mirror((0, 0, 1))
    elif s["shape"] == "twist":
        cs = CS.circle(d / 2, max(3, n // 2))
        body = cs.extrude(d, n_divisions=24, twist_degrees=float(s["twist"]), scale_top=(1.0, 1.0)).translate((0, 0, -d / 2))
        body = body ^ M.sphere(d * 0.62, 48)
    else:                                                     # a drop: a cone on a ball, faceted
        body = M.sphere(d / 2, n) + M.cylinder(d * 0.6, d / 2 * 0.98, 0.0, n).translate((0, 0, 0))
        body = body.translate((0, 0, -d * 0.15))
    bb = body.bounding_box()
    top = bb[5]
    # the cap flares out at 45 degrees like an ornament's crown, so it doesn't hang out over the ball's flat top
    cap = M.cylinder(d * 0.08, max(d * 0.12 - d * 0.08, 1.0), d * 0.12, 32).translate((0, 0, top - d * 0.02))
    ring_r, wire = s["hole_mm"] / 2 + 1.6, 1.6
    ring = (M.cylinder(wire * 2, ring_r + wire, ring_r + wire, 48) - M.cylinder(wire * 2 + 2, ring_r, ring_r, 48).translate((0, 0, -1))) \
        .rotate((90, 0, 0)).translate((0, wire, top + d * 0.06 + ring_r))
    whole = body + cap + ring
    if s["halves"]:
        low = whole ^ M.cube((d * 4, d * 4, d * 4), True).translate((0, 0, -d * 2))
        high = whole ^ M.cube((d * 4, d * 4, d * 4), True).translate((0, 0, d * 2))
        lb, hb = low.bounding_box(), high.bounding_box()
        low = low.mirror((0, 0, 1))                          # flat face down
        low = low.translate((-(lb[0] + lb[3]) / 2 - d * 0.6 - 4, 0, -low.bounding_box()[2]))
        high = high.translate((-(hb[0] + hb[3]) / 2 + d * 0.6 + 4, 0, -high.bounding_box()[2]))
        made.add(s["slot"], low, "bottom half")
        made.add(s["slot"], high, "top half")
        made.notes.append("Two halves, flat side down, so neither needs supports. Glue the flat faces together.")
    else:
        made.add(s["slot"], whole.translate((0, 0, -whole.bounding_box()[2])), "ornament")
        made.notes.append("Printed whole it needs supports underneath. Tick 'print in two halves' to avoid them.")
    return made


# ----------------------------------------------------------------------------
# Place cards: one card per name, each with a little stand it slots into
# ----------------------------------------------------------------------------
CARD_SHAPES = {"rounded": "Rounded rectangle", "arch": "Arch", "scalloped": "Scalloped", "plaque": "Plaque", "tag": "Tag"}


def card_shape(kind, w, h):
    if kind == "arch":
        return union(CS.square((w, h * 0.55)).translate((-w / 2, -h / 2)), oval(w, h * 0.9).translate((0, h * 0.05)) ^ CS.square((w, h)).translate((-w / 2, 0.05 * h - h * 0.45)))
    if kind == "scalloped":
        return scalloped(w, h)
    if kind == "plaque":
        return makers.plaque(w, h)
    if kind == "tag":
        return makers.tag(w, h)
    return rounded_rect(w, h, min(w, h) * 0.12)


def oval(w, h):
    return makers.oval(w, h)


def stand_piece(card_t, gap, length):
    """A little stand with a slot the card pushes into (slot 1.5 mm deep less than the stand is tall)."""
    h = 9.0
    foot = poly([(-length / 2, 0), (length / 2, 0), (length / 2 - 3, h), (-length / 2 + 3, h)])
    return foot, card_t + 2 * gap, h


def place_cards(s, output):
    made = Made()
    names = [ln.strip() for ln in str(s["text"]).replace("\r", "").split("\n") if ln.strip()][:24]
    if not names:
        made.warnings.append("Type the names, one per line.")
        return made
    w, h = s["width"], s["height"]
    pic = makers.picture(s["picture"], h * 0.32) if s["picture"] != "none" else CS()
    cards, letters_all = [], []
    for name in names:
        card = card_shape(s["shape"], w, h)
        text = centred(text2d.text_shape(name, s["font"], 20.0))
        room = card
        if not pic.is_empty():
            room = card - CS.square((w, h * 0.42)).translate((-w / 2, h * 0.08))
        edge = 3.4 if s["frame"] else 0.0                   # a fine line just inside the card's edge
        text = bolder(fit_inside(text, room, (0, -h * 0.12 if not pic.is_empty() else 0, w * 0.82, h * 0.4), 3.0 + edge + s["weight"], s["letter_mm"]), s["weight"])
        art = union(text, pic.translate((0, h * 0.24))) if not pic.is_empty() else text
        if s["frame"]:
            inner = card.offset(-2.4, ROUND)
            art = union(art, inner - inner.offset(-0.8, ROUND))
        cards.append(card)
        letters_all.append(art)
    cols = max(1, min(len(names), int(s["per_row"])))
    gapx, gapy = 6.0, 6.0
    if output == "3d":
        slot_w = s["card_t"] + 0.4
        for i, (card, art) in enumerate(zip(cards, letters_all)):
            dx, dy = (i % cols) * (w + gapx), -(i // cols) * (h + gapy)
            made.add(s["base_slot"], makers.soft_extrude(card, s["card_t"], 0.0, makers.soft_under(card, art, soft=0.6)).translate((dx, dy, 0)), f"card {i + 1}")
            made.add(s["letter_slot"], makers.soft_letters(art, s["letters_t"], s["card_t"]).translate((dx, dy, 0)), f"name {i + 1}")
        rows = (len(names) + cols - 1) // cols
        y0 = -rows * (h + gapy) - 8
        for i in range(len(names)):
            L = w * 0.5
            foot = rounded_rect(L, 14, 3).translate(((i % cols) * (w + gapx), y0 - (i // cols) * 20))
            body = extrude(foot, 9.0)
            slot = extrude(CS.square((L - 6, slot_w), True).translate(((i % cols) * (w + gapx), y0 - (i // cols) * 20)), 8.0, 1.6)
            made.add(s["stand_slot"], body - slot, f"stand {i + 1}")
        made.notes.append(f"{len(names)} cards, printed flat, and a little stand for each with a {slot_w:.1f} mm slot the card pushes into.")
    else:
        material = s["material"]
        for i, (card, art) in enumerate(zip(cards, letters_all)):
            dx, dy = (i % cols) * (w + gapx), -(i // cols) * (h + gapy + 18)
            tab = CS.square((w * 0.4, 6)).translate((dx - w * 0.2, dy - h / 2 - 5.5))
            made.cut(union(card.translate((dx, dy)), tab))
            made.cut(art.translate((dx, dy)), "engrave")
            stand = rounded_rect(w * 0.6, 14, 3).translate((dx, dy - h / 2 - 16))
            made.cut(stand - CS.square((w * 0.4 + 0.1, material - 0.1), True).translate((dx, dy - h / 2 - 16)))
        made.notes.append("Each card has a tab at the bottom that pushes into the slot in its little stand. "
                          "The slot is set from your material thickness; test one first.")
    return made


# ----------------------------------------------------------------------------
# Photo frame ornament or magnet
# ----------------------------------------------------------------------------
FRAME_SHAPES = {"rounded": "Rounded rectangle", "circle": "Circle", "heart": "Heart", "bauble": "Bauble", "star": "Star", "scalloped": "Scalloped"}


def photo_frame(s, output):
    made = Made()
    pw, ph = s["photo_w"], s["photo_h"]
    border = s["border"]
    neat = designed(s)                                   # one line big, the rest small
    if neat:
        text = makers.lockup(s["text"], s["font"], 20.0, s["layout"], s["weight"] * 20.0 / s["letter_mm"])
    else:
        text = words(s["text"], s["font"], 20.0) if s["text"].strip() else CS()
    tall = size_of(text)[1] * s["letter_mm"] / 20.0 if neat and not text.is_empty() else s["letter_mm"] * line_count(s["text"]) * 1.3
    t_room = (tall + 3) if not text.is_empty() else 0.0
    W, H = pw + 2 * border, ph + 2 * border + t_room
    window_rect = rounded_rect(pw - 2 * s["lip"], ph - 2 * s["lip"], 3)
    kind = s["shape"]
    if kind == "rounded":
        shape = rounded_rect(W, H, min(W, H) * 0.12)
        win_y = t_room / 2
    elif kind in SHAPES:
        size = max(W, H) * {"heart": 1.35, "star": 1.75}.get(kind, 1.2)
        shape, box = shape_of(kind, size)
        win_y = box[1] if kind in ("heart", "star") else box[1] + t_room / 2      # a heart's dip leaves no room above
    else:
        shape = rounded_rect(W, H, 6)
        win_y = t_room / 2
    if kind in ("circle", "bauble", "scalloped"):
        window_rect = circle(min(pw, ph) - 2 * s["lip"])
    elif kind in ("heart", "star"):
        # the window is a smaller copy of the frame's own heart (or star), so the border is even all round; the frame is the
        # smallest one that holds the photo with its border and leaves room for the words below
        need_below = (tall + 2) if not text.is_empty() else 0.0
        unit, ubox = shape_of(kind, 100.0)
        uw, _ = size_of(unit)
        k_photo = max(pw, ph) / uw * (1.25 if kind == "star" else 1.0)     # a star's window needs more room for the photo's corners
        start = 1 + 2 * border / (uw * k_photo)                  # a copy this much bigger leaves `border` at the sides
        for f in np.arange(start, start + 2.0, 0.05):
            S = 100.0 * k_photo * f
            shape, box = shape_of(kind, S)
            centre = (0.0, box[1] + (S * 0.02 if need_below else 0.0))
            photo_try = unit.translate((-ubox[0], -ubox[1])).scale((k_photo, k_photo)).translate(centre)
            if (photo_try - shape.offset(-2.2, ROUND)).area() > 0.3:
                continue
            column = shape ^ CS.square((pw * 0.6, photo_try.bounds()[1] - shape.bounds()[1])).translate((-pw * 0.3, shape.bounds()[1]))
            if not need_below or (not column.is_empty() and size_of(column)[1] >= need_below + 2):
                break
        window_rect = photo_try.offset(-s["lip"], ROUND)
        win_y = 0.0
    window = window_rect.translate((0, win_y))
    photo = window.offset(s["lip"], ROUND)                    # the photo is a little bigger than the window
    if (photo - shape.offset(-2.0, ROUND)).area() > 0.5:
        made.warnings.append("The photo is too big for the frame shape. Make the border bigger or the photo smaller.")
    if not text.is_empty():
        wb = window.bounds()
        below = shape - photo.offset(2.0, ROUND) - CS.square((W * 3, H * 3), True).translate((0, wb[3] + H * 1.5))
        if neat:
            text = fit_inside(text, below, (0, wb[1] - t_room / 2 - 2, W * 0.8, t_room), 1.5, s["letter_mm"], size_of(text)[1] / 20.0)
        else:
            text = bolder(fit_inside(text, below, (0, wb[1] - t_room / 2 - 2, W * 0.8, t_room), 1.5 + s["weight"], s["letter_mm"],
                                     line_count(s["text"])), s["weight"])
    front = shape - window
    if s["use"] == "ornament":
        front = makers.with_loop(front, "top", s["hole_mm"])
    if output == "3d":
        # two pieces glued together: the front (window, words) and the back with a pocket the photo slides into from the top
        made.add(s["base_slot"], makers.soft_extrude(front, s["front_t"], 0.0, makers.soft_under(front, text, soft=0.7)), "front")
        made.add(s["letter_slot"], makers.soft_letters(text, s["letters_t"], s["front_t"]), "words")
        bb = shape.bounds()
        pocket = union(photo, CS.square((size_of(photo)[0] * 0.8, (bb[3] - photo.bounds()[1]) + 2)).translate((-size_of(photo)[0] * 0.4, photo.bounds()[1])))
        pocket = pocket ^ shape.offset(-0.01, ROUND) if s["use"] != "magnet" else photo
        back_t = s["back_t"] + 0.6
        dx = size_of(front)[0] + 8
        back = extrude(shape, back_t) - extrude(pocket, 0.6 + 0.01, s["back_t"])
        if s["use"] == "magnet":
            back = back - extrude(CS.circle(s["magnet_d"] / 2 + 0.15, 48), s["magnet_t"] + 0.2 + 0.01, -0.01)
        made.add(s["base_slot"], back.translate((dx, 0, 0)), "back")
        how = "slides in from the top" if s["use"] != "magnet" else "sits in the pocket"
        made.notes.append(f"Two pieces: the front, and the back with a 0.6 mm deep pocket for a {pw:g} x {ph:g} mm photo (it {how}). "
                          "Glue the front onto the back, pocket side up.")
    else:
        made.cut(front)
        made.cut(text, "engrave")
        dx = size_of(front)[0] + 8
        made.cut(shape.translate((dx, 0)))
        made.cut(shape.translate((2 * dx, 0)))
        made.cut(photo.translate((2 * dx, 0)))
        made.notes.append("Three layers, left to right: the front, the back, and a middle with a hole the photo sits in. "
                          "Use thin card or 1.5 mm wood for the middle.")
    return made


# ----------------------------------------------------------------------------
# Gift card holder: the card slides in under little lips on the front, with the name underneath
# ----------------------------------------------------------------------------
def gift_card(s, output):
    made = Made()
    cw, ch, ct = s["card_w"], s["card_h"], s["card_t"]
    gap = 0.4
    neat = designed(s)                                   # one line big, the rest small
    if neat:
        text = makers.lockup(s["text"], s["font"], s["letter_mm"], s["layout"], s["weight"])
        t_room = size_of(text)[1] + 7 if not text.is_empty() else 0
    else:
        text = words(s["text"], s["font"], 20.0) if s["text"].strip() else CS()
        t_room = s["letter_mm"] * line_count(s["text"]) * 1.35 + 4 if not text.is_empty() else 0
    rail = 5.0
    W, H = cw + 2 * gap + 2 * rail, ch + gap + rail + t_room + 2
    plate = rounded_rect(W, H, 6)
    pb = plate.bounds()
    card = CS.square((cw + 2 * gap, ch + gap + 10)).translate((-(cw + 2 * gap) / 2, pb[3] - (ch + gap) - 2))
    window = CS.square((cw - 2 * 3, ch + 10)).translate((-(cw - 6) / 2, pb[3] - (ch + gap) - 2 + 3))
    if not text.is_empty():
        below = CS.square((W - 8, t_room - 2)).translate((-(W - 8) / 2, pb[1] + 1))
        if neat:
            text = fit_inside(text, below, (0, pb[1] + t_room / 2, W * 0.85, t_room * 0.8), 0.8, s["letter_mm"], size_of(text)[1] / s["letter_mm"])
        else:
            text = bolder(fit_inside(text, below, (0, pb[1] + t_room / 2, W * 0.85, t_room * 0.8), 0.5 + s["weight"], s["letter_mm"],
                                     line_count(s["text"])), s["weight"])
    if output == "3d":
        base_t, lip_t = s["base_t"], 1.2
        made.add(s["base_slot"], extrude(plate, base_t), "back")
        round_card = (card.offset(rail, ROUND) ^ plate) - window      # rails at the sides and bottom, with lips over the card's edges
        rails = extrude(round_card, ct + gap + lip_t, base_t) - extrude(card, ct + gap, base_t)
        made.add(s["base_slot"], rails, "lips")
        made.add(s["letter_slot"], makers.soft_letters(text, s["letters_t"], base_t), "name")
        made.notes.append(f"The card ({cw:g} x {ch:g} mm) slides in from the top, under the little lips at the sides and bottom.")
    else:
        made.cut(plate)
        dx = W + 8
        made.cut((plate - card).translate((dx, 0)))
        made.cut((plate - window).translate((2 * dx, 0)))
        made.cut(text.translate((2 * dx, 0)), "engrave")
        made.notes.append("Three layers, left to right: the back, a middle with a card-shaped gap open at the top (use material as thick as "
                          "the card, or a little more), and the front with a window. Glue them in that order; the card slides in from the top.")
    return made


# ----------------------------------------------------------------------------
# Countdown board: numbered holes and a peg that moves along each day
# ----------------------------------------------------------------------------
def countdown(s, output):
    made = Made()
    n, cols = int(s["days"]), int(s["columns"])
    rows = (n + cols - 1) // cols
    pitch = s["peg_d"] + s["number_mm"] + 8
    grid_w, grid_h = cols * pitch, rows * pitch
    neat = designed(s)                                   # one line big, the rest small
    if neat:
        title = makers.lockup(s["text"], s["font"], s["title_mm"], s["layout"])
        t_h = size_of(title)[1] + 2 if not title.is_empty() else 0
    else:
        title = words(s["text"], s["font"], 20.0) if s["text"].strip() else CS()
        t_h = s["title_mm"] * line_count(s["text"]) * 1.3 if not title.is_empty() else 0
    W = grid_w + 2 * s["border"]
    H = grid_h + t_h + 3 * s["border"]
    board = rounded_rect(W, H, 8)
    bb = board.bounds()
    if not title.is_empty():
        area = CS.square((W - 2 * s["border"], t_h)).translate((-(W - 2 * s["border"]) / 2, bb[3] - s["border"] - t_h))
        title = fit_inside(title, area, (0, bb[3] - s["border"] - t_h / 2, W * 0.9, t_h), 0.5, s["title_mm"],
                           size_of(title)[1] / s["title_mm"] if neat else line_count(s["text"]))
    holes, numbers = [], []
    x0, y0 = -grid_w / 2 + pitch / 2, bb[1] + s["border"] + grid_h - pitch / 2
    for i in range(n):
        day = n - i if s["order"] == "down" else i + 1
        x, y = x0 + (i % cols) * pitch, y0 - (i // cols) * pitch
        holes.append(CS.circle(s["peg_d"] / 2 + 0.2, 48).translate((x, y + s["number_mm"] * 0.45)))
        num = centred(text2d.text_shape(str(day), s["font_numbers"], s["number_mm"]))
        numbers.append(num.translate((x, y - s["peg_d"] / 2 - 1.5)))
    holes_cs, nums = union(*holes), union(*numbers)
    board = makers.hole_at(board, "corners", 4, 3) if s["hang"] else board
    peg_top = makers.picture(s["peg"], s["peg_d"] * 2.6) if s["peg"] != "none" else CS.circle(s["peg_d"] * 1.2, 48)
    if output == "3d":
        made.add(s["base_slot"], extrude(board, s["base_t"]) - extrude(holes_cs, s["base_t"] + 1, -0.5), "board")
        made.add(s["letter_slot"], makers.soft_letters(union(title, nums), s["letters_t"], s["base_t"]), "words and numbers")
        px = W / 2 + s["peg_d"] * 2 + 8
        made.add(s["peg_slot"], extrude(peg_top.translate((px, 0)), 3.0), "peg top")
        made.add(s["peg_slot"], extrude(CS.circle(s["peg_d"] / 2 - 0.15, 48).translate((px, 0)), s["base_t"] + 3.0 - 0.5, 3.0 - 0.01), "peg")
        made.notes.append("Print the peg as it sits (its top flat on the bed, the pin pointing up). Each day, move it to the next number.")
    else:
        made.cut(board)
        made.cut(holes_cs)
        made.cut(union(title, nums), "engrave")
        made.cut(peg_top.translate((W / 2 + s["peg_d"] * 2 + 8, 0)))
        made.notes.append(f"Glue a {s['peg_d']:g} mm dowel to the back of the little cut-out to make the peg.")
    return made


# ----------------------------------------------------------------------------
# Laser only: a colouring kit (shapes to cut out and colour or paint)
# ----------------------------------------------------------------------------
KIT_SETS = {"christmas": ("Christmas", ["bauble", "star", "tree", "stocking", "bell", "snowflake", "mitten", "gingerbread"]),
            "hearts": ("Hearts and stars", ["heart", "star", "heart", "star", "circle", "scalloped"]),
            "house": ("Little houses", ["house", "house", "tree", "star", "circle", "heart"]),
            "pictures": ("Little pictures", ["p:heart", "p:star", "p:bow", "p:paw", "p:crown", "p:flower", "p:snowflake", "p:note"])}


def colouring_kit(s, output):
    made = Made()
    kinds = KIT_SETS[s["set"]][1]
    n = int(s["count"])
    size = s["size"]
    names = [ln.strip() for ln in str(s["text"]).replace("\r", "").split("\n") if ln.strip()]
    pieces = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        if kind.startswith("p:"):
            pic = makers.picture(kind[2:], size * 0.8)
            shape = pic.offset(size * 0.06, ROUND, circular_segments=32)
            inside = pic
        else:
            shape, box = shape_of(kind, size)
            inside = shape.offset(-s["border"], ROUND)
        label = CS()
        if names:
            label = text2d.text_shape(names[i % len(names)], s["font"], 20.0)
            if not label.is_empty() and not kind.startswith("p:"):
                _, box = shape_of(kind, size)
                label = fit_inside(label, inside, box, 2.0, s["letter_mm"])
            else:
                label = CS()
        pieces.append((shape, inside, label))
    cols = max(1, int(s["columns"]))
    pitch_x = max(size_of(p[0])[0] for p in pieces) + s["gap"]
    pitch_y = max(size_of(p[0])[1] for p in pieces) + s["gap"]
    for i, (shape, inside, label) in enumerate(pieces):
        dx, dy = (i % cols) * pitch_x, -(i // cols) * pitch_y
        hole = CS()
        if s.get("hole", True):                       # a hanging hole near the top, if there is room for it
            b = shape.bounds()
            for down in (6.0, 9.0, 12.0):
                spot = CS.circle(1.75, 32).translate(((b[0] + b[2]) / 2, b[3] - down))
                if (spot - shape.offset(-2.0, ROUND)).is_empty():
                    hole = spot
                    break
        made.cut((shape - hole).translate((dx, dy)) if not hole.is_empty() else shape.translate((dx, dy)))
        if s["lines"]:
            line_in = inside - hole.offset(2.5, ROUND) if not hole.is_empty() else inside
            if s.get("line_how", "engrave") == "engrave":     # one bold line to colour up to (a score line cuts two)
                ring = line_in.offset(0.45, ROUND) - line_in.offset(-0.45, ROUND)
                made.cut(ring.translate((dx, dy)), "engrave")
            else:
                made.cut(line_in.translate((dx, dy)), "score")
        if not label.is_empty():
            made.cut(label.translate((dx, dy)), "score" if s["label"] == "score" else "engrave")
    if s["frame"]:
        allc = union(*[p[0].translate(((i % cols) * pitch_x, -(i // cols) * pitch_y)) for i, p in enumerate(pieces)])
        b = allc.bounds()
        made.cut(rounded_rect(b[2] - b[0] + 2 * s["gap"], b[3] - b[1] + 2 * s["gap"], 4).translate(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)))
        made.notes.append("A sheet outline is cut round the pieces. To keep the pieces in the sheet for a pop-out kit, turn on tabs (bridges) "
                          "in LightBurn for the shapes' cut layer.")
    made.notes.append(f"{n} shapes to colour or paint. The blue lines are scored, as a border to colour inside.")
    return made


# ----------------------------------------------------------------------------
# Laser only: a monogram wreath engraving
# ----------------------------------------------------------------------------
def leaf(length, width):
    pts = []
    for t in np.linspace(0, math.pi, 24):
        pts.append((math.cos(t) * length / 2, math.sin(t) * width / 2))
    for t in np.linspace(math.pi, 2 * math.pi, 24):
        pts.append((math.cos(t) * length / 2, math.sin(t) * width / 2 * 0.8))
    return poly(pts)


def wreath(d, leaf_mm, gap_deg, rng_seed=3):
    """Leaves round a circle `d` mm across, in two rows, from the top down each side to a gap of `gap_deg` degrees at the
    bottom (where a name can go)."""
    rng = random.Random(rng_seed)
    R = d / 2
    parts = []
    step = math.degrees(leaf_mm * 0.8 / R)
    for side in (-1, 1):
        for i, t in enumerate(np.arange(gap_deg / 2, 180 - 1, step)):
            ang = -90 + side * t
            rad = math.radians(ang)
            tangent = ang + 90 * side
            for rr, tilt in ((R + leaf_mm * 0.26, 32), (R - leaf_mm * 0.26, -32)):
                lf = leaf(leaf_mm * rng.uniform(0.85, 1.05), leaf_mm * 0.34).rotate(tangent + side * tilt * (1 if i % 2 else 0.8))
                parts.append(lf.translate((rr * math.cos(rad), rr * math.sin(rad))))
    stem = CS.circle(R + 0.5, 128) - CS.circle(R - 0.5, 128)
    half = math.radians(gap_deg / 2 + 2)
    gap = poly([(0, 0), (R * 2 * math.sin(half), -R * 2 * math.cos(half)), (0, -R * 2.2), (-R * 2 * math.sin(half), -R * 2 * math.cos(half))])
    return union(*parts, stem - gap)


def monogram_wreath(s, output):
    made = Made()
    d = s["size"]
    initial = (str(s["initial"]).strip() or "M")[:1].upper()
    w = wreath(d * 0.8, s["leaf_mm"], s["gap"])
    letter = centred(text2d.text_shape(initial, s["letter_font"], d * 0.36))
    inner = circle(d * 0.8 - s["leaf_mm"] * 1.6)
    if not letter.is_empty():
        letter = fit_inside(letter, inner, (0, d * 0.03, d * 0.4, d * 0.4), 1.0, d * 0.4)
    name = words(s["text"], s["name_font"], 20.0) if s["text"].strip() else CS()
    if not name.is_empty():
        ribbon = CS.square((d * 0.62, d * 0.14), True).translate((0, -d * 0.36)) ^ circle(d - 10)
        name = fit_inside(name, ribbon, (0, -d * 0.36, d * 0.55, d * 0.12), 0.5, d * 0.1)
    art = union(w, letter, name)
    if s["cut"] != "none":
        outline = circle(d) if s["cut"] == "circle" else scalloped(d, d)
        made.cut(outline)
    made.cut(art, "engrave")
    made.notes.append("Engrave it onto a wooden round, a chopping board, a box lid or a sign." if s["cut"] == "none" else
                      "The circle is cut out round the engraving.")
    return made


# ----------------------------------------------------------------------------
# The list of templates
# ----------------------------------------------------------------------------
TEMPLATES = {
    "ornament": {
        "title": "Name ornament", "group": GROUP, "outputs": ["3d", "laser"], "build": ornament,
        "about": "A name (and a year) on a bauble, star, heart, tree, stocking, mitten, bell, house, snowflake or gingerbread person. The words fit themselves to the shape.",
        "fields": [TEXT("Mia\n2026", lines=True), FONT("Pacifico"), makers.LAYOUT("first"),
                   CHOICE("shape", "Shape", "bauble", {k: v[0] for k, v in SHAPES.items()}), MM("size", "Ornament height", 80, 40, 220),
                   MM("letter_mm", "Biggest letters", 24, 5, 60), F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1), HANG, MM("hole_mm", "Hole size", 4, 2, 10),
                   CHECK("rim", "A raised edge round it", True), MM("rim_w", "Edge width", 2.4, 1, 8), RIM_STYLE,
                   only(MM("base_t", "Thickness", 3, 1.5, 10), "3d"), only(MM("letters_t", "Raised letter height", 1.2, 0.4, 5), "3d"),
                   SLOT("base_slot", "Ornament colour", 2), SLOT("letter_slot", "Letters and edge colour", 1), LASER_LETTERS]},
    "tags": {
        "title": "Gift and pet tags", "group": GROUP, "outputs": ["3d", "laser"], "build": tags,
        "about": "Gift, stocking, bag, luggage and pet tags: pick the shape, type the words, and choose where the hole goes.",
        "fields": [TEXT("To: Mia\nFrom: Santa", lines=True), FONT("Fredoka Bold"), makers.LAYOUT("first"),
                   CHOICE("shape", "Shape", "luggage", TAG_SHAPES), MM("width", "Width", 70, 25, 200), MM("height", "Height", 38, 15, 150),
                   MM("letter_mm", "Biggest letters", 13, 3, 40), F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5),
                   MM("weight", "Fatten the letters", 0.2, -1, 3, step=0.1),
                   CHOICE("hole", "Hole", "left", {"left": "On the left", "top": "At the top", "loop": "A loop on top", "none": "None"}),
                   MM("hole_mm", "Hole size", 5, 2, 12), CHECK("rim", "A raised edge in the letters' colour", True),
                   only(MM("base_t", "Thickness", 2.5, 1.2, 8), "3d"), only(MM("letters_t", "Raised letter height", 1, 0.4, 4), "3d"),
                   SLOT("base_slot", "Tag colour", 2), SLOT("letter_slot", "Letters colour", 1), LASER_LETTERS]},
    "coaster": {
        "title": "Coaster", "group": GROUP, "outputs": ["3d", "laser"], "build": coaster,
        "about": "Round, square, hexagon, scalloped or heart coasters with words or a little picture, and a lip round the edge if you like.",
        "fields": [TEXT("The\nSmiths", lines=True), FONT("Pacifico"), makers.LAYOUT("last"), CHOICE("shape", "Shape", "round", COASTER_SHAPES),
                   MM("size", "Size across", 95, 60, 160), CHOICE("picture", "Little picture", "none", makers.PICTURES),
                   MM("letter_mm", "Biggest letters", 22, 4, 50), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1),
                   CHECK("lip", "A lip round the edge", True), MM("lip_w", "Lip width", 3, 1, 10),
                   only(CHOICE("style", "Words", "raised", {"raised": "Raised", "inlaid": "Inlaid (flush, in another colour)"}), "3d"),
                   only(MM("base_t", "Thickness", 4, 2, 10), "3d"), only(MM("letters_t", "Design height", 1.2, 0.4, 3), "3d"),
                   only(MM("lip_h", "Lip height", 1.2, 0.4, 4), "3d"),
                   SLOT("base_slot", "Coaster colour", 2), SLOT("letter_slot", "Design colour", 1), SLOT("lip_slot", "Lip colour", 1)]},
    "family_crossword": {
        "title": "Family names crossword", "group": GROUP, "outputs": ["3d", "laser"], "build": family_crossword,
        "about": "Your family's names laid out crossing each other like a crossword: an ornament, a sign or a gift.",
        "fields": [TEXT("Mum\nDad\nAmelia\nOliver\nMax", label="Names, one per line", lines=True), FONT("Fredoka Bold"),
                   MM("cell", "Square size", 14, 6, 40), MM("border", "Border round the squares", 3, 0, 15),
                   CHOICE("highlight", "Pick out", "first", {"first": "The first name, in its own colour", "none": "Nothing"}),
                   CHOICE("hang", "Hang it by", "none", {"loop": "A loop on top", "hole": "A hole near the top", "none": "Nothing (a sign or a gift)"}),
                   MM("hole_mm", "Hole size", 4, 2, 10),
                   only(MM("base_t", "Back thickness", 2.5, 1.2, 8), "3d"), only(MM("tile_t", "Squares stand up", 1, 0.4, 4), "3d"),
                   only(MM("letters_t", "Raised letter height", 0.8, 0.4, 3), "3d"),
                   SLOT("base_slot", "Back colour", 3), SLOT("tile_slot", "Squares colour", 1), SLOT("letter_slot", "Letters colour", 3),
                   SLOT("highlight_slot", "First name colour", 2)]},
    "family_tree": {
        "title": "Family tree ornament", "group": GROUP, "outputs": ["3d", "laser"], "build": family_tree,
        "about": "Everyone's names in rows on an evergreen tree. For all year round, or add a star on top for Christmas.",
        "fields": [TEXT("Mum\nDad\nAmelia\nOliver\nMax\nNana", label="Names, one per line", lines=True),
                   CHOICE("tree", "Tree", "evergreen", {"evergreen": "Full evergreen", "fir": "Fir with drooping boughs", "plain": "Plain, with three tiers",
                                                        "names": "The names make the tree (an outline behind)"}),
                   makers.when(FONT("Fredoka Bold"), tree=["evergreen", "fir", "plain"]),
                   makers.when(F("script_font", "Font", "font", "Pacifico"), tree=["names"]),
                   MM("size", "Tree height", 110, 45, 250),
                   makers.when(MM("letter_mm", "Biggest letters", 12, 3, 30), tree=["evergreen", "fir", "plain"]),
                   makers.when(CHECK("two_colours", "Names in two colours, row by row", True), tree=["names"]),
                   makers.when(F("trunk_text", "On the trunk (a year, optional)", "text", ""), tree=["names"]),
                   MM("weight", "Fatten the letters", 0.2, -1, 3, step=0.1), CHECK("star", "A star on top (for Christmas)", False),
                   CHOICE("hang", "Hang it by", "loop", {"loop": "A loop on top", "hole": "A hole near the top", "none": "Nothing"}),
                   MM("hole_mm", "Hole size", 4, 2, 10),
                   only(MM("base_t", "Thickness", 3, 1.5, 10), "3d"), only(MM("letters_t", "Raised letter height", 1, 0.4, 5), "3d"),
                   makers.when(SLOT("base_slot", "Tree colour", 5), tree=["evergreen", "fir", "plain"]),
                   makers.when(SLOT("outline_slot", "Outline colour", 8), tree=["names"]),
                   makers.when(SLOT("letter_slot", "Names colour", 1), tree=["evergreen", "fir", "plain"]),
                   makers.when(SLOT("names_slot", "Names colour", 4), tree=["names"]),
                   makers.when(SLOT("name2_slot", "Every other row", 2), tree=["names"]),
                   makers.when(SLOT("star_slot", "Star colour", 4), tree=["evergreen", "fir", "plain"]),
                   makers.when(SLOT("gold_slot", "Star colour", 6), tree=["names"]),
                   LASER_LETTERS]},
    "snowflake": {
        "title": "Snowflake maker", "group": GROUP, "outputs": ["3d", "laser"], "build": snowflake_maker,
        "about": "Every number makes a different six-armed snowflake. Add a name in the middle if you like.",
        "fields": [F("seed", "Snowflake number", "number", 7, min=1, max=9999, step=1), MM("size", "Size across", 80, 40, 220),
                   MM("arm_w", "Arm thickness", 3, 1.6, 10, step=0.2), TEXT("", label="Name in the middle (optional)"), FONT("Pacifico"),
                   F("centre", "Middle size (% of the snowflake)", "number", 42, min=20, max=70, step=2), MM("letter_mm", "Biggest letters", 10, 3, 30),
                   MM("weight", "Fatten the letters", 0.2, -1, 3, step=0.1),
                   CHOICE("hang", "Hang it by", "loop", {"loop": "A loop on top", "none": "Nothing"}), MM("hole_mm", "Hole size", 4, 2, 10),
                   only(MM("base_t", "Thickness", 3, 1.5, 10), "3d"), only(MM("letters_t", "Name stands up", 1, 0.4, 4), "3d"),
                   SLOT("base_slot", "Snowflake colour", 1), SLOT("letter_slot", "Name colour", 6)]},
    "layered": {
        "title": "Layered ornament", "group": GROUP, "outputs": ["3d", "laser"], "build": layered,
        "about": "A split monogram (the name in a band across a big initial), or an initial with a name across it, in layers of different colours.",
        "fields": [F("initial", "Initial", "text", "M"), TEXT("Mia", label="Name"),
                   CHOICE("style", "Style", "split", {"split": "Split monogram", "across": "Initial with the name across it"}),
                   F("letter_font", "Initial font", "font", "Arial Black"), F("name_font", "Name font", "font", "Pacifico"),
                   CHOICE("shape", "Back", "circle", LAYER_SHAPES), MM("size", "Size", 80, 40, 220), MM("border", "Gaps and borders", 2.5, 1, 8),
                   F("band", "Band height (% of the initial)", "number", 34, min=18, max=60, step=2),
                   CHOICE("name_style", "Name in the band", "raised", {"raised": "Raised on the band", "cut": "Cut through the band"}),
                   F("name_lift", "Name up or down (%)", "number", 0, min=-40, max=40, step=2),
                   CHOICE("hang", "Hang it by", "loop", {"loop": "A loop on top", "hole": "A hole near the top", "none": "Nothing"}),
                   MM("hole_mm", "Hole size", 4, 2, 10),
                   only(MM("layer_t", "Each layer's thickness", 1.6, 0.8, 6), "3d"), only(MM("letters_t", "Name stands up", 0.8, 0.4, 3), "3d"),
                   SLOT("back_slot", "Back colour", 2), SLOT("letter_slot", "Initial colour", 1), SLOT("band_slot", "Band colour", 3),
                   SLOT("name_slot", "Name colour", 1)]},
    "geometric": {
        "title": "Geometric bauble", "group": GROUP, "outputs": ["3d"], "build": geometric,
        "about": "A faceted 3D bauble: a ball, diamond, star, twist or drop, with a hanging ring. Prints in two halves with no supports.",
        "fields": [CHOICE("shape", "Shape", "faceted", GEO_SHAPES), MM("size", "Size", 60, 25, 150),
                   F("facets", "Facets", "number", 10, min=5, max=24, step=1), F("twist", "Twist (degrees, twisted bauble)", "number", 90, min=0, max=360, step=15),
                   MM("hole_mm", "Ring hole", 4, 2, 10), CHECK("halves", "Print in two halves (no supports)", True), SLOT("slot", "Filament", 2)]},
    "place_cards": {
        "title": "Place cards", "group": GROUP, "outputs": ["3d", "laser"], "build": place_cards,
        "about": "A place card for every name (one per line), each with a little stand. For weddings, parties and Christmas dinner.",
        "fields": [TEXT("Ana\nBen\nCleo\nDev", label="Names, one per line", lines=True), FONT("Pacifico"),
                   CHOICE("shape", "Card shape", "rounded", CARD_SHAPES), MM("width", "Card width", 80, 40, 160), MM("height", "Card height", 40, 20, 100),
                   CHOICE("picture", "Little picture above the name", "none", makers.PICTURES), MM("letter_mm", "Biggest letters", 14, 4, 40),
                   MM("weight", "Fatten the letters", 0.2, -1, 3, step=0.1), CHECK("frame", "A fine line round the edge", True),
                   F("per_row", "Cards in a row (on the bed)", "number", 2, min=1, max=6, step=1),
                   only(MM("card_t", "Card thickness", 2, 1.2, 5), "3d"), only(MM("letters_t", "Raised letter height", 0.8, 0.4, 3), "3d"),
                   only(MM("material", "Material thickness", 3, 1, 8), "laser"),
                   SLOT("base_slot", "Card colour", 1), SLOT("letter_slot", "Letters colour", 4), SLOT("stand_slot", "Stand colour", 4)]},
    "photo_frame": {
        "title": "Photo frame ornament", "group": GROUP, "outputs": ["3d", "laser"], "build": photo_frame,
        "about": "A little frame for a photo, as an ornament, a magnet or a keepsake, with words underneath. You type the photo size.",
        "fields": [TEXT("Mia\n2026", lines=True), FONT("Pacifico"), makers.LAYOUT("first"), CHOICE("shape", "Shape", "rounded", FRAME_SHAPES),
                   MM("photo_w", "Photo width", 50, 20, 150), MM("photo_h", "Photo height", 50, 20, 150), MM("border", "Frame border", 8, 3, 30),
                   MM("lip", "Frame covers the photo's edge by", 2, 1, 5), MM("letter_mm", "Letter height", 10, 4, 30),
                   MM("weight", "Fatten the letters", 0.2, -1, 3, step=0.1),
                   CHOICE("use", "It's for", "ornament", {"ornament": "An ornament (loop on top)", "magnet": "A magnet", "keepsake": "A keepsake"}),
                   MM("hole_mm", "Loop hole", 4, 2, 10), MM("magnet_d", "Magnet width", 10, 3, 30), MM("magnet_t", "Magnet thickness", 2, 0.5, 6),
                   only(MM("front_t", "Front thickness", 2, 1.2, 6), "3d"), only(MM("back_t", "Back thickness", 2, 1.2, 6), "3d"),
                   only(MM("letters_t", "Words stand up", 0.8, 0.4, 3), "3d"),
                   SLOT("base_slot", "Frame colour", 2), SLOT("letter_slot", "Words colour", 1)]},
    "gift_card": {
        "title": "Gift card holder", "group": GROUP, "outputs": ["3d", "laser"], "build": gift_card,
        "about": "A holder a gift card slides into, with a name underneath. Sized for a normal bank-card-size gift card.",
        "fields": [TEXT("Happy Birthday\nMia", lines=True), FONT("Pacifico"), makers.LAYOUT("last"), MM("letter_mm", "Biggest letters", 13, 4, 30),
                   MM("weight", "Fatten the letters", 0.2, -1, 3, step=0.1),
                   MM("card_w", "Card width", 85.6, 50, 120, step=0.1), MM("card_h", "Card height", 54, 30, 90, step=0.1),
                   MM("card_t", "Card thickness", 0.8, 0.3, 3, step=0.1),
                   only(MM("base_t", "Back thickness", 1.6, 1, 5), "3d"), only(MM("letters_t", "Words stand up", 0.8, 0.4, 3), "3d"),
                   SLOT("base_slot", "Holder colour", 2), SLOT("letter_slot", "Words colour", 1)]},
    "countdown": {
        "title": "Countdown board", "group": GROUP, "outputs": ["3d", "laser"], "build": countdown,
        "about": "A board with numbered holes and a peg you move each day: sleeps until Christmas, a birthday or a holiday.",
        "fields": [TEXT("Sleeps until\nChristmas", lines=True), FONT("Pacifico"), makers.LAYOUT("last"), F("font_numbers", "Numbers font", "font", "Poppins Bold"),
                   F("days", "How many days", "number", 24, min=3, max=60, step=1), F("columns", "Numbers in a row", "number", 6, min=2, max=12, step=1),
                   CHOICE("order", "Numbers go", "down", {"down": "Down (24, 23 … 1)", "up": "Up (1, 2 … 24)"}),
                   MM("title_mm", "Title letters", 16, 6, 50), MM("number_mm", "Number height", 8, 4, 20), MM("peg_d", "Peg width", 5, 3, 10),
                   MM("border", "Border", 10, 4, 30), CHOICE("peg", "Peg top", "star", makers.PICTURES), CHECK("hang", "Hanging holes", True),
                   only(MM("base_t", "Board thickness", 4, 2.5, 10), "3d"), only(MM("letters_t", "Words stand up", 1, 0.4, 3), "3d"),
                   SLOT("base_slot", "Board colour", 5), SLOT("letter_slot", "Words colour", 1), SLOT("peg_slot", "Peg colour", 4)]},
    "colouring_kit": {
        "title": "Colouring kit", "group": "Laser only", "outputs": ["laser"], "build": colouring_kit,
        "about": "Wooden shapes to cut out for children to colour or paint: a bold engraved line inside each, a hanging hole for the tree, names if you like, in a pop-out sheet.",
        "fields": [CHOICE("set", "Shapes", "christmas", {k: v[0] for k, v in KIT_SETS.items()}), F("count", "How many", "number", 8, min=1, max=40, step=1),
                   MM("size", "Each shape's size", 70, 25, 150), F("columns", "Shapes in a row", "number", 4, min=1, max=10, step=1),
                   MM("gap", "Gap between shapes", 4, 1, 20), CHECK("lines", "A line inside each shape to colour up to", True),
                   makers.when(CHOICE("line_how", "The line is", "engrave", {"engrave": "Engraved (one bold line)", "score": "Scored (a thin cut line)"}), lines=[True]),
                   MM("border", "Line in from the edge", 4, 1, 15), CHECK("hole", "A hanging hole in each", True),
                   TEXT("", label="Names (one per line, optional)", lines=True), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 10, 3, 30),
                   CHOICE("label", "Names are", "score", {"score": "Scored outline (to colour in)", "engrave": "Engraved"}),
                   CHECK("frame", "Cut a sheet outline round them (pop-out kit)", True)]},
    "monogram_wreath": {
        "title": "Monogram wreath", "group": "Laser only", "outputs": ["laser"], "build": monogram_wreath,
        "about": "A wreath of leaves round a big initial, with a name below: engrave it on a sign, a board or a box, or cut it out as a round.",
        "fields": [F("initial", "Initial", "text", "M"), TEXT("The Millers", label="Name below"), F("letter_font", "Initial font", "font", "Pacifico"),
                   F("name_font", "Name font", "font", "Fredoka Bold"), MM("size", "Size across", 150, 50, 400), MM("leaf_mm", "Leaf size", 12, 5, 40),
                   F("gap", "Gap at the bottom (degrees)", "number", 100, min=20, max=140, step=5),
                   CHOICE("cut", "Cut out", "circle", {"circle": "A circle round it", "scalloped": "A scalloped round", "none": "Nothing (engrave on something you have)"})]},
    "magnet": {
        "title": "Name magnet", "group": GROUP, "outputs": ["3d", "laser"], "build": magnet,
        "about": "A name or shape magnet with a pocket that fits the magnet you have: type its size.",
        "fields": [TEXT("Mia"), FONT("Luckiest Guy"), CHOICE("shape", "Shape", "outline", MAGNET_SHAPES),
                   MM("letter_mm", "Letter height", 18, 6, 60), MM("border", "Space round the words", 4, 1, 20),
                   F("curve", "Curve the words (%)", "number", 0, min=-100, max=100, step=5), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1),
                   MM("magnet_d", "Magnet width", 10, 3, 40), MM("magnet_t", "Magnet thickness", 2, 0.5, 10),
                   only(MM("base_t", "Back thickness", 3.5, 2, 12), "3d"), only(MM("letters_t", "Raised letter height", 1.2, 0.4, 5), "3d"),
                   SLOT("base_slot", "Back colour", 2), SLOT("letter_slot", "Letters colour", 1)]},
}


def _join_library():
    """Add these templates to the maker library (whichever of the two files is loaded first)."""
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        makers.GROUPS.insert(1, GROUP)


_join_library()
