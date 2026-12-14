"""Make-a-face board (Build list 43, with the face idea from 12): a feelings toy for children about 3 to 6 with a
grown-up. A flat, chunky head with shallow dips, and swap-in pieces that sit in the dips to make a face.

  the key trick   every piece of one kind is on the SAME blank, so any piece fits its dip: every eye is on the same round
                  blank, every mouth on the same lozenge, every pair of eyebrows on the same long bar, every cheek on the
                  same round blank. The feature itself is raised on the blank in a second colour.
  board           the head (lion, child, bear, cat or robot): 6 mm thick with soft top edges, dips 3 mm deep, a finger
                  notch at every dip, a raised nose, and two key-shaped notches in the top edge.
  pieces          eyes (open, closed, wide, sleepy), mouths (happy, sad, surprised, cross, silly, worried), eyebrow bars
                  (calm, cross, worried, puzzled) and cheeks (rosy, freckles). Blanks are 5 mm thick, so they stand
                  2 mm proud of the board and are easy to pinch.
  topper          hair, a mane, a hat, a crown, a bow or an antenna: a flat piece that lies against the top of the head
                  and drops into the two notches like a jigsaw piece.
  tray            a second board with a dip for every spare piece (if you like).
  plates          grouped by colour: the head; eyes and mouths (cream blanks); eyebrows and cheeks (head-colour blanks);
                  toppers; the tray. No plate needs more than four colours.

Everything prints flat, as it is used, with no supports. The dips use your push fit plus a little easy play (never
scaled), so pieces lift out. Colours are each head's own (six filament slots); the brief is
research/face-board-art-direction.md.
"""
from __future__ import annotations

import functools
import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, extrude

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
GROUP = "Games and puzzles"

# filament slots
HEAD, LIGHT, DARK, BLUSH, TOP, TRIM = 1, 2, 3, 4, 5, 6

# sizes (mm), never scaled
EASY = 0.25               # easy play added to your push fit (0.4 mm in all at the usual 0.15 push fit)
PLATE = 6.0               # the board, the tray and the toppers
FLOOR = 3.0               # the board under each dip (so the dips are 3 mm deep)
BLANK_T = 5.0             # every piece's blank (2 mm proud of the board)
UP = 1.2                  # how far a feature stands up from its blank
SINK = 0.4                # and how far each colour is set into it (so the colours print as one piece)
NOSE_UP = 1.6             # the board's own raised details
INSET = 2.2               # features stop this far inside the blank's edge (on the flat, clear of the rounded edge)
NOTCH_R = 6.0             # the finger notch at each dip
NOTCH_OUT = 1.0           # how far outside the dip's edge the notch's middle is
WALL = 2.5                # the least wall between two dips
KNOB_W, KNOB_H, NECK_W, KNOB_IN = 15.0, 9.0, 7.0, 9.0     # the topper's two jigsaw knobs: a soft block on a short neck
                                                          # (flat shoulders, so the topper can't pull away)
LINE = 3.2                # drawn lines (smiles, eyebrows); nothing is thinner than 2.4
BED_EDGE = 10.0           # kept clear on the bed
TRAY_EDGE = 6.0           # from the tray's outermost dips to its edge

SIZES = {
    "small": {"name": "Small (about 160 mm across)", "W": 160.0, "eye": 35.0, "cheek": 32.5, "mouth": (66.0, 30.0),
              "brow": (100.0, 18.0)},
    "big": {"name": "Big (about 190 mm across): bigger pieces for small hands", "W": 190.0, "eye": 42.0, "cheek": 34.0,
            "mouth": (80.0, 36.0), "brow": (120.0, 18.0)},
}
# where the dips are, in head widths from the middle of the head
AT = {"eye": (0.2, 0.1), "cheek": (0.33, -0.14), "mouth": (0.0, -0.28), "brow": (0.0, 0.31), "nose": (0.0, -0.085)}
KNOB_X = 0.1

SETS = {"small": "Small set: 3 feelings (happy, sad, surprised)",
        "full": "Full set: 6 feelings (adds cross, silly and worried)"}
# what is in each set: (kind, design, how many)
CONTENTS = {
    "small": [("eye", "open", 2), ("eye", "closed", 2),
              ("mouth", "happy", 1), ("mouth", "sad", 1), ("mouth", "surprised", 1),
              ("brow", "calm", 1), ("brow", "cross", 1),
              ("cheek", "rosy", 2)],
    "full": [("eye", "open", 2), ("eye", "closed", 2), ("eye", "wide", 2), ("eye", "sleepy", 2),
             ("mouth", "happy", 1), ("mouth", "sad", 1), ("mouth", "surprised", 1), ("mouth", "cross", 1),
             ("mouth", "silly", 1), ("mouth", "worried", 1),
             ("brow", "calm", 1), ("brow", "cross", 1), ("brow", "worried", 1), ("brow", "puzzled", 1),
             ("cheek", "rosy", 2), ("cheek", "freckles", 2)],
}
TOPPERS_IN = {"small": 1, "full": 3}
ON_THE_FACE = [("brow", "calm"), ("eye", "open"), ("eye", "open"), ("cheek", "rosy"), ("cheek", "rosy"), ("mouth", "happy")]
KIND_NAMES = {"eye": "eye", "mouth": "mouth", "brow": "eyebrows", "cheek": "cheek"}
BLANK_SLOT = {"eye": LIGHT, "mouth": LIGHT, "brow": HEAD, "cheek": HEAD}

HEADS = {
    "lion": {"name": "Lion", "toppers": ["curly_mane", "spiky_mane", "crown"],
             "colours": ["#F2A93B", "#FFF3DC", "#3A2A20", "#F0877A", "#B9591C", "#FFD84A"],
             "names": ["amber", "cream", "dark brown", "coral pink", "rust orange", "bright gold"]},
    "child": {"name": "Child", "toppers": ["curly_hair", "bunches", "bobble_hat"],
              "colours": ["#FFD166", "#FFF8EA", "#3B2B24", "#F4829B", "#7A4A2B", "#3FA7D6"],
              "names": ["sunny yellow", "cream", "dark brown", "rosy pink", "chestnut brown", "sky blue"]},
    "bear": {"name": "Bear", "toppers": ["bobble_hat", "party_hat", "bow"],
             "colours": ["#B07A4F", "#F6E7CC", "#33241C", "#F2958A", "#D9463B", "#FFF8EA"],
             "names": ["honey brown", "cream", "dark brown", "peach pink", "berry red", "white"]},
    "cat": {"name": "Cat", "toppers": ["bow", "crown", "party_hat"],
            "colours": ["#9AA5B8", "#FBF6EC", "#2C2F3A", "#F6A5B7", "#E9548A", "#F6C945"],
            "names": ["soft grey", "cream", "charcoal", "pale pink", "raspberry pink", "gold"]},
    "robot": {"name": "Robot", "toppers": ["antennas", "bulb", "party_hat"],
              "colours": ["#4DB6C4", "#F1F7F7", "#22323F", "#FF7A59", "#F2C14E", "#E5484D"],
              "names": ["teal", "white", "navy", "coral", "yellow", "red"]},
}
TOPPER_NAMES = {"curly_mane": "Curly mane", "spiky_mane": "Spiky tuft", "crown": "Crown", "curly_hair": "Curly hair",
                "bunches": "Bunches", "bobble_hat": "Bobble hat", "party_hat": "Party hat", "bow": "Bow",
                "antennas": "Antennas", "bulb": "Light bulb"}


# ----------------------------------------------------------------------------
# Flat-shape helpers
# ----------------------------------------------------------------------------
def disc(r, at=(0.0, 0.0), n=72):
    return CS.circle(float(r), n).translate((float(at[0]), float(at[1])))


def ellipse(rx, ry, at=(0.0, 0.0), n=96):
    return CS.circle(1.0, n).scale((float(rx), float(ry))).translate((float(at[0]), float(at[1])))


def above(y):
    return CS.square((2000.0, 1000.0), True).translate((0.0, y + 500.0))


def below(y):
    return CS.square((2000.0, 1000.0), True).translate((0.0, y - 500.0))


def tidy(cs, r):
    """Drop anything thinner than 2r (slivers left by a cut) and keep the rest as it was."""
    return cs.offset(-r, ROUND).offset(r, ROUND, circular_segments=48) ^ cs


def soften(cs, r):
    """Round every corner, pointing out or in, by about r."""
    return cs.offset(-r, ROUND).offset(2 * r, ROUND, circular_segments=48).offset(-r, ROUND, circular_segments=48)


def stroke(pts, w):
    """A drawn line of width w with round ends, through the points."""
    pts = [(float(x), float(y)) for x, y in pts]
    dots = [CS.circle(w / 2.0, 24).translate(p) for p in pts]
    return makers.union(*[CS.batch_hull([a, b]) for a, b in zip(dots, dots[1:])])


def curve(fn, x0, x1, n=24):
    return [(x, fn(x)) for x in np.linspace(x0, x1, n)]


def stadium(w, h):
    return makers.rounded_rect(w, h, h / 2.0)


def edge_r(outline, deg):
    """How far the edge of a shape is from (0, 0) in the direction `deg` (the shape must be seen whole from its middle)."""
    pts = np.vstack(outline.to_polygons())
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    rad = np.hypot(pts[:, 0], pts[:, 1])
    order = np.argsort(ang)
    return float(np.interp((float(deg) + 180.0) % 360.0 - 180.0, ang[order], rad[order], period=360.0))


def edge_pt(outline, deg, out=0.0):
    r = edge_r(outline, deg) + out
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def top_at(outline, x):
    """The highest point of a shape above `x`."""
    strip = outline ^ CS.square((0.2, 4000.0), True).translate((x, 0.0))
    return strip.bounds()[3]


def chamfered(cs, h, soft=1.5, chamfer=0.8):
    """A flat shape `h` tall on the bed: a 45 degree chamfer round the bottom, rounded over at the top."""
    k = 3
    base = makers.union_solids([extrude(cs.offset(-(chamfer - chamfer * i / k), ROUND), chamfer / k + 0.01, chamfer * i / k)
                                for i in range(k)])
    return base + makers.soft_extrude(cs, h - chamfer, chamfer, soft)


def layered(base_slot, base_cs, t, layers, up=UP, soft=1.0, soft_up=0.5, clip=None):
    """A flat piece `t` thick with features raised on it: [(slot, solid)], the base first. `layers` are [(slot, shape)],
    later ones lying over earlier ones. Each colour is set SINK into the base, so they print as one piece."""
    keep = (clip if clip is not None else base_cs.offset(-INSET, ROUND))
    shapes = []
    for k, (slot, cs) in enumerate(layers):
        cs = cs ^ keep
        for _, later in layers[k + 1:]:
            cs = cs - later
        cs = tidy(cs, 0.5)
        if not cs.is_empty():
            shapes.append((slot, cs))
    body = chamfered(base_cs, t, soft=soft, chamfer=0.6)
    out = []
    for slot, cs in shapes:
        sol = makers.soft_extrude(cs, SINK + up, t - SINK, soft_up)
        body = body - sol
        out.append((slot, sol))
    return [(base_slot, body)] + out


def whole(parts):
    return makers.union_solids([sol for _, sol in parts])


# ----------------------------------------------------------------------------
# The pieces: every kind has ONE blank; the feature is raised on it
# ----------------------------------------------------------------------------
def blank(kind, size):
    """The one outline every piece of a kind shares, about (0, 0)."""
    sz = SIZES[size]
    if kind in ("eye", "cheek"):
        return CS.circle(sz[kind] / 2.0, 128)
    return stadium(*sz[kind])


def dip(kind, size, gap):
    """The dip a kind of piece sits in: its blank and the gap all round."""
    return blank(kind, size).offset(gap, ROUND, circular_segments=128)


def _eye(design, R):
    A = R - INSET - 0.3
    glint = disc(0.2 * A, (-0.24 * A, 0.27 * A))
    if design == "open":
        return [(DARK, disc(0.64 * A) - glint)]
    if design == "wide":
        return [(DARK, disc(0.36 * A) - disc(0.11 * A, (-0.13 * A, 0.14 * A), 32))]
    if design == "sleepy":                                  # a lid over the top half (turn the piece and it looks cross)
        lid = disc(A + 5.0) ^ above(0.0)
        return [(DARK, disc(0.64 * A) ^ below(0.0)), (HEAD, lid), (DARK, stroke([(-R, 0.0), (R, 0.0)], LINE))]
    arc = [(0.6 * A * math.cos(math.radians(a)), -0.22 * A + 0.6 * A * math.sin(math.radians(a))) for a in np.linspace(20, 160, 24)]
    return [(DARK, stroke(arc, max(LINE, 0.2 * A)))]         # closed: a happy arch (one on its own is a wink)


def _mouth(design, w, h):
    x0 = 0.29 * w
    if design == "happy":                                   # an open smile with a tongue
        smile = soften(ellipse(0.33 * w, 0.56 * h, (0.0, 0.22 * h)) ^ below(0.22 * h), 1.2)
        tongue = ellipse(0.17 * w, 0.24 * h, (0.0, -0.33 * h)) ^ smile.offset(-1.3, ROUND)
        return [(DARK, smile), (BLUSH, tongue)]
    if design == "sad":
        return [(DARK, stroke(curve(lambda x: 0.13 * h - 0.3 * h * (x / x0) ** 2, -x0, x0), LINE + 0.4))]
    if design == "surprised":
        return [(DARK, ellipse(0.14 * w, 0.33 * h))]
    if design == "cross":                                   # a zigzag: gritted teeth
        xs = np.linspace(-x0, x0, 7)
        return [(DARK, stroke([(x, (0.13 if k % 2 else -0.13) * h) for k, x in enumerate(xs)], LINE))]
    if design == "silly":                                   # a smile with the tongue out
        smile = stroke(curve(lambda x: -0.1 * h + 0.26 * h * (x / x0) ** 2, -x0, x0), LINE + 0.4)
        tongue = stadium(0.17 * w, 0.36 * h).translate((0.1 * w, -0.2 * h))
        return [(BLUSH, tongue), (DARK, smile)]
    return [(DARK, stroke(curve(lambda x: 0.1 * h * math.sin(2 * math.pi * x / (0.29 * w)), -x0, x0, 40), LINE))]   # worried


def _brow(design, w, h, ex, eye_d):
    L = 0.3 * eye_d
    d = h / 2.0 - INSET - LINE / 2.0 - 0.4                  # how far up or down a brow's end can go
    left = {"calm": (0.0, 0.0, d), "cross": (d, -d, 0.0), "worried": (-d, d, 0.0), "puzzled": (0.3 * d, 0.3 * d, 0.7 * d)}[design]
    right = {"puzzled": (-0.6 * d, -0.6 * d, 0.0)}.get(design, left)
    out = []
    for side, (outer, inner, arch) in ((-1, left), (1, right)):
        pts = [(side * (ex + L * (1 - 2 * t)), outer + (inner - outer) * t + arch * (1 - (2 * t - 1) ** 2) - (arch * 0.5 if arch else 0.0))
               for t in np.linspace(0, 1, 16)]
        out.append(stroke(pts, LINE))
    return [(DARK, makers.union(*out))]


def _cheek(design, R):
    A = R - INSET
    if design == "rosy":
        return [(BLUSH, disc(0.72 * A))]
    r = max(1.7, 0.15 * A)
    return [(DARK, makers.union(*[disc(r, (0.42 * A * math.cos(math.radians(a)), 0.42 * A * math.sin(math.radians(a))), 32)
                                  for a in (90, 210, 330)]))]


@functools.lru_cache(maxsize=None)
def piece(kind, design, size):
    """One piece as it prints and as it sits (flat, on z = 0, about (0, 0)): [(slot, solid)], the blank first."""
    sz = SIZES[size]
    if kind == "eye":
        layers = _eye(design, sz["eye"] / 2.0)
    elif kind == "mouth":
        layers = _mouth(design, *sz["mouth"])
    elif kind == "brow":
        layers = _brow(design, *sz["brow"], AT["eye"][0] * sz["W"], sz["eye"])
    else:
        layers = _cheek(design, sz["cheek"] / 2.0)
    return layered(BLANK_SLOT[kind], blank(kind, size), BLANK_T, layers)


def piece_name(kind, design):
    return {"eye": f"Eye ({design})", "mouth": f"Mouth ({design})", "brow": f"Eyebrows ({design})", "cheek": f"Cheek ({design})"}[kind]


# ----------------------------------------------------------------------------
# The heads
# ----------------------------------------------------------------------------
def head_main(head, W):
    """The head without its ears: the same soft square-ish round for every animal, square for the robot."""
    return makers.rounded_rect(W, W, (0.12 if head == "robot" else 0.42) * W)


def _cat_ear(W, side, k=1.0):
    c = np.array([0.35 * W, 0.47 * W])
    pts = [c + k * (np.array(p) * W - c) for p in ((0.13, 0.42), (0.42, 0.7), (0.47, 0.22))]
    return soften(makers.poly([(side * x, y) for x, y in pts]), 0.035 * W * k)


def head_outline(head, W):
    """The head's outline (ears and all), before the topper's notches are cut."""
    main = head_main(head, W)
    if head == "lion":
        return main + disc(0.095 * W, (0.36 * W, 0.37 * W)) + disc(0.095 * W, (-0.36 * W, 0.37 * W))
    if head == "bear":
        return main + disc(0.15 * W, (0.36 * W, 0.37 * W)) + disc(0.15 * W, (-0.36 * W, 0.37 * W))
    if head == "cat":
        return main + _cat_ear(W, 1) + _cat_ear(W, -1)
    if head == "child":
        return main + disc(0.075 * W, (0.5 * W, 0.0)) + disc(0.075 * W, (-0.5 * W, 0.0))
    return main + makers.rounded_rect(0.1 * W, 0.24 * W, 0.03 * W).translate((0.5 * W, 0.0)) \
        + makers.rounded_rect(0.1 * W, 0.24 * W, 0.03 * W).translate((-0.5 * W, 0.0))        # robot: side bolts


def head_details(head, W):
    """The board's own raised details: [(slot, shape)] (the nose, the insides of the ears)."""
    main = head_main(head, W)
    nx, ny = AT["nose"][0] * W, AT["nose"][1] * W
    out = []
    if head == "lion":
        nose = soften(makers.poly([(-0.062 * W, 0.03 * W), (0.062 * W, 0.03 * W), (0.0, -0.04 * W)]), 0.014 * W)
        out.append((DARK, nose.translate((nx, ny))))
        for s in (-1, 1):
            out.append((BLUSH, disc(0.052 * W, (s * 0.365 * W, 0.378 * W))))
    elif head == "bear":
        out.append((DARK, ellipse(0.055 * W, 0.04 * W, (nx, ny))))
        for s in (-1, 1):
            out.append((LIGHT, disc(0.085 * W, (s * 0.37 * W, 0.385 * W)) - main.offset(0.012 * W, ROUND)))
    elif head == "cat":
        nose = soften(makers.poly([(-0.04 * W, 0.022 * W), (0.04 * W, 0.022 * W), (0.0, -0.03 * W)]), 0.01 * W)
        out.append((BLUSH, nose.translate((nx, ny))))
        for s in (-1, 1):
            out.append((BLUSH, _cat_ear(W, s, 0.55) - main.offset(0.012 * W, ROUND)))
    elif head == "child":
        out.append((BLUSH, ellipse(0.036 * W, 0.03 * W, (nx, ny))))
    else:                                                   # robot: a bolt for a nose, and a rivet in each corner
        out.append((BLUSH, makers.rounded_rect(0.075 * W, 0.075 * W, 0.02 * W).translate((nx, ny))))
        out.append((DARK, makers.union(*[disc(0.02 * W, (sx * 0.41 * W, sy * 0.41 * W), 32) for sx in (-1, 1) for sy in (-1, 1)])))
    return out


def knobs(head, W):
    """The topper's two jigsaw knobs where they sit in the head: a soft block on a short neck, each side of the middle."""
    out = []
    main = head_main(head, W)
    for s in (-1, 1):
        x = s * KNOB_X * W
        y = top_at(main, x)
        out.append(makers.rounded_rect(KNOB_W, KNOB_H, 2.0).translate((x, y - KNOB_IN))
                   + CS.square((NECK_W, KNOB_IN + 5.0), True).translate((x, y - KNOB_IN / 2.0 + 2.5)))
    return makers.union(*out)


def dips_for(size):
    """Where the face's dips are: [(kind, x, y, (notch direction))]."""
    W = SIZES[size]["W"]
    ex, ey = AT["eye"][0] * W, AT["eye"][1] * W
    cx, cy = AT["cheek"][0] * W, AT["cheek"][1] * W
    return [("brow", 0.0, AT["brow"][1] * W, (0, -1)),
            ("eye", -ex, ey, (-1, 0)), ("eye", ex, ey, (1, 0)),
            ("cheek", -cx, cy, (0, -1)), ("cheek", cx, cy, (0, -1)),
            ("mouth", 0.0, AT["mouth"][1] * W, (0, -1))]


def notch_at(kind, size, x, y, way, gap):
    """The finger notch beside a dip: a round bite out of its edge, on the side `way`."""
    b = blank(kind, size).bounds()
    reach = (b[2] if way[0] else b[3]) + gap + NOTCH_OUT
    return disc(NOTCH_R, (x + way[0] * reach, y + way[1] * reach), 48)


def _cut_dips(body, spots, size, gap):
    """Cut the dips (with eased mouths) and their finger notches into a plate PLATE thick."""
    cuts = []
    for kind, x, y, way in spots:
        d = dip(kind, size, gap)
        cuts.append(extrude(d, PLATE, FLOOR).translate((x, y, 0.0)))
        cuts.append(M.batch_hull([extrude(d, 0.01, PLATE - 0.6), extrude(d.offset(0.6, ROUND), 0.01, PLATE)]).translate((x, y, 0.0)))
        cuts.append(extrude(notch_at(kind, size, x, y, way, gap), PLATE, FLOOR))
    return body - makers.union_solids(cuts)


def board(head, size, gap):
    """The head board as it prints and is used (on z = 0): [(slot, solid)], the head itself first."""
    W = SIZES[size]["W"]
    outline = head_outline(head, W) - knobs(head, W).offset(gap, ROUND, circular_segments=64)
    spots = dips_for(size)
    holes = makers.union(*[dip(k, size, gap).translate((x, y)) + notch_at(k, size, x, y, way, gap) for k, x, y, way in spots])
    body = _cut_dips(chamfered(outline, PLATE, soft=1.6), spots, size, gap)
    out = []
    for slot, cs in head_details(head, W):
        cs = tidy((cs ^ outline.offset(-2.6, ROUND)) - holes.offset(2.0, ROUND), 0.6)
        if cs.is_empty():
            continue
        sol = makers.soft_extrude(cs, SINK + NOSE_UP, PLATE - SINK, 0.7)
        body = body - sol
        out.append((slot, sol))
    return [(HEAD, body)] + out


# ----------------------------------------------------------------------------
# The toppers: flat pieces that lie against the top of the head and drop into its two notches
# ----------------------------------------------------------------------------
def _ring(main, a0, a1, out_by, n=90):
    """A band round the head from angle a0 to a1 (degrees), reaching `out_by` beyond the edge (and a little inside it)."""
    outer = [edge_pt(main, a, out_by) for a in np.linspace(a0, a1, n)]
    inner = [edge_pt(main, a, -8.0) for a in np.linspace(a1, a0, n)]
    return makers.poly(outer + inner)


def _art(kind, head, W):
    """A topper's shape before the head is cut out of it, and its raised details: (base slot, shape, [(slot, shape)])."""
    main = head_main(head, W)
    T = top_at(main, 0.0)
    u = W
    if kind == "curly_mane" or kind == "curly_hair":
        a0, a1 = (-24.0, 204.0) if kind == "curly_mane" else (22.0, 158.0)
        n = 17 if kind == "curly_mane" else 9
        r = (0.1 if kind == "curly_mane" else 0.11) * u
        curls = [disc(r, edge_pt(main, a, 0.04 * u)) for a in np.linspace(a0, a1, n)]
        shape = makers.union(_ring(main, a0, a1, 0.06 * u), *curls)
        if kind == "curly_hair":                            # a little clip in the hair
            return TOP, shape, [(TRIM, disc(0.04 * u, edge_pt(main, 52.0, 0.065 * u), 40))]
        return TOP, shape, []
    if kind == "spiky_mane":                                # a tuft of spikes over the top of the head
        a0, a1, n = 54.0, 126.0, 5                          # (between the ears)
        angs = np.linspace(a0, a1, 2 * n + 1)
        pts = [edge_pt(main, a, (0.2 if k % 2 else 0.08) * u) for k, a in enumerate(angs)]
        pts += [edge_pt(main, a, -8.0) for a in np.linspace(a1, a0, 60)]
        return TOP, soften(makers.poly(pts), 0.012 * u), []
    if kind == "bunches":
        band = _ring(main, 28.0, 152.0, 0.07 * u)
        buns = [disc(0.15 * u, (s * 0.37 * u, 0.5 * u)) for s in (-1, 1)]
        ties = [disc(0.042 * u, (s * 0.265 * u, 0.515 * u), 40) for s in (-1, 1)]
        return TOP, soften(makers.union(band, *buns), 0.01 * u), [(TRIM, makers.union(*ties))]
    if kind == "bobble_hat":
        dome = ellipse(0.31 * u, 0.3 * u, (0.0, T + 0.03 * u)) ^ above(T + 0.02 * u)
        brim = makers.rounded_rect(0.7 * u, 0.115 * u, 0.05 * u).translate((0.0, T + 0.035 * u))
        bobble = disc(0.07 * u, (0.0, T + 0.35 * u))
        stripe = (dome ^ above(T + 0.15 * u) ^ below(T + 0.2 * u))
        return TOP, makers.union(dome, brim, bobble), [(TRIM, brim.offset(-0.012 * u, ROUND)), (TRIM, stripe),
                                                        (TRIM, bobble.offset(-0.012 * u, ROUND))]
    if kind == "party_hat":
        cone = soften(makers.poly([(-0.2 * u, T - 0.07 * u), (0.2 * u, T - 0.07 * u), (0.0, T + 0.4 * u)]), 0.02 * u)
        pom = disc(0.058 * u, (0.0, T + 0.385 * u))
        bands = makers.union(stroke([(-0.3 * u, T + 0.04 * u), (0.3 * u, T + 0.16 * u)], 0.05 * u),
                             stroke([(-0.3 * u, T + 0.17 * u), (0.3 * u, T + 0.29 * u)], 0.05 * u)) ^ cone.offset(-0.016 * u, ROUND)
        return TOP, cone + pom, [(TRIM, bands - pom.offset(0.01 * u, ROUND)), (TRIM, pom.offset(-0.012 * u, ROUND))]
    if kind == "crown":
        pts = [(-0.23, -0.07), (-0.25, 0.27), (-0.12, 0.13), (0.0, 0.31), (0.12, 0.13), (0.25, 0.27), (0.23, -0.07)]
        band = soften(makers.poly([(x * u, T + y * u) for x, y in pts]), 0.012 * u)
        balls = makers.union(*[disc(0.036 * u, (x * u, T + y * u), 40) for x, y in ((-0.245, 0.275), (0.0, 0.315), (0.245, 0.275))])
        jewels = makers.union(*[disc(0.028 * u, (x * u, T + 0.07 * u), 40) for x in (-0.13, 0.0, 0.13)])
        return TRIM, band + balls, [(BLUSH, jewels)]
    if kind == "bow":
        yc = T + 0.075 * u
        loops = [CS.batch_hull([disc(0.105 * u, (s * 0.19 * u, yc)), disc(0.035 * u, (s * 0.03 * u, yc))]) for s in (-1, 1)]
        inner = [CS.batch_hull([disc(0.055 * u, (s * 0.2 * u, yc)), disc(0.02 * u, (s * 0.1 * u, yc))]) for s in (-1, 1)]
        knot = makers.rounded_rect(0.1 * u, 0.13 * u, 0.035 * u).translate((0.0, yc))
        return TOP, makers.union(knot, *loops), [(TRIM, makers.union(*inner)), (TRIM, knot.offset(-0.012 * u, ROUND))]
    base = makers.rounded_rect(0.36 * u, 0.1 * u, 0.03 * u).translate((0.0, T + 0.025 * u))
    if kind == "antennas":
        stalks = [CS.square((0.05 * u, 0.22 * u), True).translate((s * 0.11 * u, T + 0.13 * u)) for s in (-1, 1)]
        balls = [disc(0.062 * u, (s * 0.11 * u, T + 0.27 * u)) for s in (-1, 1)]
        return TOP, makers.union(base, *stalks, *balls), [(TRIM, makers.union(*[b.offset(-0.012 * u, ROUND) for b in balls]))]
    stalk = CS.square((0.07 * u, 0.16 * u), True).translate((0.0, T + 0.1 * u))            # the light bulb
    bulb = disc(0.105 * u, (0.0, T + 0.25 * u))
    return TOP, makers.union(base, stalk, bulb), [(TRIM, bulb.offset(-0.014 * u, ROUND))]


@functools.lru_cache(maxsize=None)
def topper(kind, head, size, gap):
    """A topper where it sits on the head (flat, on z = 0, the head's middle at (0, 0)): [(slot, solid)], its body first."""
    W = SIZES[size]["W"]
    slot, art, details = _art(kind, head, W)
    seat = head_outline(head, W).offset(gap, ROUND, circular_segments=64)
    body = tidy(art - seat, 1.6)
    parts = sorted(body.decompose(), key=lambda p: -p.area())
    body = parts[0]                                         # (the one piece that sits on the head; any crumb is dropped)
    shape = body + knobs(head, W)
    flat = body.offset(-INSET, ROUND)
    return layered(slot, shape, PLATE, details, up=UP, soft=1.5, soft_up=0.6, clip=flat)


# ----------------------------------------------------------------------------
# The tray for the spare pieces
# ----------------------------------------------------------------------------
def spare(set_):
    """The pieces that are not on the face: [(kind, design)], biggest kinds first."""
    left = [(k, d) for k, d, n in CONTENTS[set_] for _ in range(n)]
    for kd in ON_THE_FACE:
        left.remove(kd)
    return left


def _rows(items, limit, space):
    """Tidy rows: items [(w, h, what)] put in rows no wider than `limit`, each new item in the first row with room.
    Returns [[(x, y, what)]] with (0, 0) in the middle of it all, and the size of the whole."""
    rows = []
    for w, h, what in sorted(items, key=lambda i: (-i[1], -i[0])):
        for row in rows:
            if row["w"] + space + w <= limit + 1e-6:
                row["items"].append((w, h, what))
                row["w"] += space + w
                break
        else:
            rows.append({"w": w, "h": h, "items": [(w, h, what)]})
    total_h = sum(r["h"] for r in rows) + space * (len(rows) - 1)
    total_w = max(r["w"] for r in rows)
    out, y = [], total_h / 2.0
    for row in rows:
        x = -row["w"] / 2.0
        for w, h, what in row["items"]:
            out.append((x + w / 2.0, y - row["h"] / 2.0, what))
            x += w + space
        y -= row["h"] + space
    return out, (total_w, total_h)


def tray_plan(set_, size, gap):
    """Where each spare piece's dip is in the tray: [(kind, design, x, y)], and the tray's outline."""
    items = []
    for kind, design in spare(set_):
        b = blank(kind, size).bounds()
        items.append((b[2] - b[0] + 2 * gap + NOTCH_R + NOTCH_OUT, b[3] - b[1] + 2 * gap, (kind, design)))
    if not items:
        return [], None
    placed, (w, h) = _rows(items, 256.0 - BED_EDGE - 2 * TRAY_EDGE - 2.0, WALL)
    spots = [(k, d, x - (NOTCH_R + NOTCH_OUT) / 2.0, y) for x, y, (k, d) in placed]
    return spots, makers.rounded_rect(w + 2 * TRAY_EDGE, h + 2 * TRAY_EDGE, 12.0)


def tray(set_, size, gap):
    """The tray as it prints (on z = 0) and where its dips are."""
    spots, outline = tray_plan(set_, size, gap)
    if outline is None:
        return None, []
    body = _cut_dips(chamfered(outline, PLATE, soft=1.6), [(k, x, y, (1, 0)) for k, d, x, y in spots], size, gap)
    return body, spots


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def gap_now():
    from . import calibrate
    return float(calibrate.current()["fit"]) + EASY


def _size(parts):
    bb = np.array([sol.bounding_box() for _, sol in parts])
    lo, hi = bb[:, :3].min(axis=0), bb[:, 3:].max(axis=0)
    return lo, hi


def _plates(pid, title, objects, bed):
    """Lay objects [(name, [(slot, solid)])] out in tidy rows, on as many plates as it takes."""
    limit = min(bed[0], bed[1]) - BED_EDGE
    todo = []
    for name, parts in objects:
        lo, hi = _size(parts)
        todo.append((hi[0] - lo[0], hi[1] - lo[1], (name, parts, (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0)))
    plates = []
    while todo:
        take, rest = [], []
        for item in sorted(todo, key=lambda i: (-i[1], -i[0])):         # as many as fit one bed, biggest first
            trial, (w, h) = _rows(take + [item], limit, 5.0)
            (take if (h <= limit or not take) else rest).append(item)
        placed, _ = _rows(take, limit, 5.0)
        objs = [{"name": name, "parts": [(sl, sol.translate((x - cx, y - cy, 0.0)), name) for sl, sol in parts]}
                for x, y, (name, parts, cx, cy) in placed]
        plates.append(objs)
        todo = rest
    many = len(plates) > 1
    return [{"id": pid + (f"_{k + 1}" if many else ""), "title": title + (f" ({k + 1} of {len(plates)})" if many else ""),
             "objects": objs} for k, objs in enumerate(plates)]


@functools.lru_cache(maxsize=None)
def _fits_small(kind, design, size):
    from . import checks, repair
    return bool(checks.fits_cylinder(repair.from_manifold(whole(piece(kind, design, size)))[0])["fits"])


def face_board(s, output, folder=None, bed=None):
    from . import calibrate, checks, repair
    made = makers.Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    gap = fit + EASY
    head = s["head"] if s["head"] in HEADS else "lion"
    set_ = s["set"] if s["set"] in SETS else "full"
    size = s["size"] if s["size"] in SIZES else "big"
    with_tray = bool(s["tray"])
    hd, sz = HEADS[head], SIZES[size]
    W = sz["W"]
    who = hd["name"].lower()

    brd = board(head, size, gap)
    contents = CONTENTS[set_]
    tops = hd["toppers"][:TOPPERS_IN[set_]]
    top_parts = {k: topper(k, head, size, gap) for k in tops}
    tr, tr_spots = tray(set_, size, gap) if with_tray else (None, [])

    # the plates, grouped by colour
    made.plates = [{"id": "head", "title": "Head", "objects": [{"name": "Head", "parts": [(sl, sol, "Head") for sl, sol in brd]}]}]
    light = [(piece_name(k, d), list(piece(k, d, size))) for k, d, n in contents if BLANK_SLOT[k] == LIGHT for _ in range(n)]
    same = [(piece_name(k, d), list(piece(k, d, size))) for k, d, n in contents if BLANK_SLOT[k] == HEAD for _ in range(n)]
    made.plates += _plates("eyes_mouths", "Eyes and mouths", light, bed)
    made.plates += _plates("brows_cheeks", "Eyebrows and cheeks", same, bed)
    made.plates += _plates("toppers", "Toppers", [(TOPPER_NAMES[k], list(top_parts[k])) for k in tops], bed)
    if tr is not None:
        made.plates.append({"id": "tray", "title": "Tray", "objects": [{"name": "Tray", "parts": [(HEAD, tr, "Tray")]}]})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]

    # the picture: one face made (the first topper on), the spare pieces in their tray (or laid out) beside it
    shown = [(sl, sol, "Head") for sl, sol in brd]
    spots = dips_for(size)
    for (kind, design), (_, x, y, _) in zip(ON_THE_FACE, spots):
        shown += [(sl, sol.translate((x, y, FLOOR)), piece_name(kind, design)) for sl, sol in piece(kind, design, size)]
    shown += [(sl, sol, TOPPER_NAMES[tops[0]]) for sl, sol in top_parts[tops[0]]]
    lo, hi = _size([(sl, sol) for sl, sol, _ in shown])
    left = spare(set_)
    if tr is not None:
        tb = tr.bounding_box()
        at = (hi[0] + 14.0 - tb[0], (lo[1] + hi[1]) / 2.0 - 0.06 * W)
        shown.append((HEAD, tr.translate((at[0], at[1], 0.0)), "Tray"))
        for kind, design, x, y in tr_spots:
            shown += [(sl, sol.translate((at[0] + x, at[1] + y, FLOOR)), piece_name(kind, design)) for sl, sol in piece(kind, design, size)]
        x_next, y_row = hi[0] + 14.0, at[1] + tb[4] + 12.0
    else:
        items = []
        for kind, design in left:
            b = blank(kind, size).bounds()
            items.append((b[2] - b[0], b[3] - b[1], (kind, design)))
        placed, (w, h) = _rows(items, 1.15 * W, 6.0)
        ax, ay = hi[0] + 16.0 + w / 2.0, (lo[1] + hi[1]) / 2.0 - 0.06 * W
        for x, y, (kind, design) in placed:
            shown += [(sl, sol.translate((ax + x, ay + y, 0.0)), piece_name(kind, design)) for sl, sol in piece(kind, design, size)]
        x_next, y_row = hi[0] + 16.0, ay + h / 2.0 + 12.0
    for k in tops[1:]:                                     # the other toppers lie above the spare pieces
        tlo, thi = _size(top_parts[k])
        if (thi[0] - tlo[0]) > 0.9 * W:                    # (a second mane is too big to show beside the rest: it goes behind)
            shown += [(sl, sol.translate((-tlo[0] - (thi[0] - tlo[0]) / 2.0, hi[1] + 14.0 - tlo[1], 0.0)), TOPPER_NAMES[k])
                      for sl, sol in top_parts[k]]
            continue
        shown += [(sl, sol.translate((x_next - tlo[0], y_row - tlo[1], 0.0)), TOPPER_NAMES[k]) for sl, sol in top_parts[k]]
        x_next += thi[0] - tlo[0] + 10.0
    made.preview = shown
    made.view = 0.12
    made.palette = list(hd["colours"]) + ["#8A8F98", "#C9CDD3"]

    # sizes and checks
    limit = (bed[0] - BED_EDGE, bed[1] - BED_EDGE)
    for pl in made.plates:
        lo, hi = _size([(sl, sol) for o in pl["objects"] for sl, sol, _ in o["parts"]])
        if hi[0] - lo[0] > limit[0] + 0.01 or hi[1] - lo[1] > limit[1] + 0.01:
            made.warnings.append(f"The plate \"{pl['title']}\" is {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} mm, bigger than your "
                                 f"printer's {bed[0]:g} x {bed[1]:g} mm bed. Choose the small board"
                                 + (", or leave out the tray." if pl["id"] == "tray" else "."))
    small = sorted({KIND_NAMES[k] for k, d, n in contents if _fits_small(k, d, size)})
    small_tops = [TOPPER_NAMES[k].lower() for k in tops
                  if checks.fits_cylinder(repair.from_manifold(whole(top_parts[k]))[0])["fits"]]
    cyl = f"the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep)"
    if small or small_tops:
        made.warnings.append("Size check: these pieces fit " + cyl + ", the size used to judge choking hazards for children "
                             "under 3: " + ", ".join([f"the {n} pieces" for n in small] + [f"the {n}" for n in small_tops])
                             + ". (A size check only, not a safety test: play together with a grown-up.)")
    else:
        made.notes.append(f"Size check: every piece is too big to fit inside {cyl}: the smallest, a cheek, is "
                          f"{sz['cheek']:g} mm across. (A size check only, not a safety test: play together with a grown-up.)")

    n_pieces = sum(n for _, _, n in contents)
    feelings = "happy, sad and surprised" if set_ == "small" else "happy, sad, surprised, cross, silly and worried"
    lo, hi = _size(brd)
    made.notes.insert(0, f"A make-a-face board: a {who}'s head {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} mm with {n_pieces} "
                      f"swap-in pieces ({sum(n for k, _, n in contents if k == 'eye')} eyes, "
                      f"{sum(n for k, _, n in contents if k == 'mouth')} mouths, "
                      f"{sum(n for k, _, n in contents if k == 'brow')} eyebrow bars, "
                      f"{sum(n for k, _, n in contents if k == 'cheek')} cheeks) and {len(tops)} "
                      f"topper{'s' if len(tops) != 1 else ''} ({', '.join(TOPPER_NAMES[k].lower() for k in tops)})"
                      + (", with a tray for the spare pieces." if tr is not None else "."))
    made.notes.append(f"Play ideas (about age 3 to 6, with a grown-up): \"Show me a sad {who}.\" \"Make the face you have "
                      f"when it is your birthday.\" Make a face and let the other person guess the feeling. Copy your own "
                      f"face in a mirror. Tell a little story and change the face as it goes. This set makes {feelings} "
                      "faces, and plenty in between.")
    made.notes.append("Little tricks: the eyes are round, so they turn: a sleepy eye turned a little looks cross, and a "
                      "closed eye turned upside down is fast asleep. One closed eye and one open eye is a wink. Any mouth "
                      "or eyebrow bar can go in upside down too.")
    made.notes.append(f"Every piece of one kind is the same shape underneath, so any eye fits either eye dip, any mouth fits "
                      f"the mouth dip, and so on. The dips are your {fit:g} mm push fit plus {EASY:g} mm of easy play all "
                      f"round and {PLATE - FLOOR:g} mm deep; the pieces stand {BLANK_T - (PLATE - FLOOR):g} mm proud. Put a "
                      "fingertip in the round notch beside a piece to tip it out.")
    made.notes.append("The topper lies flat on the table against the top of the head: its two knobs drop into the "
                      "two notches from above, like a jigsaw piece.")
    c = hd["names"]
    made.notes.append(f"Colours: filament 1 {c[0]} (the head, the tray, the eyebrow and cheek pieces), filament 2 {c[1]} "
                      f"(the eye and mouth pieces), filament 3 {c[2]} (eyes, mouths, eyebrows), filament 4 {c[3]} (cheeks "
                      f"and tongues), filament 5 {c[4]} and filament 6 {c[5]} (the toppers and their trims).")
    made.notes.append(f"How it prints, no supports, everything flat as it is used: {len(made.plates)} plates, grouped by "
                      "colour so no plate needs more than four colours ("
                      + "; ".join(pl["title"].lower() for pl in made.plates) + "). With a one-colour printer, print each "
                      f"plate in its main colour and add a pause {BLANK_T - SINK:g} mm up on the piece plates "
                      f"({PLATE - SINK:g} mm on the head and toppers) to swap to the dark colour for the raised features, "
                      "or colour them in with a paint pen.")
    made.notes.append("The head and tray look solid but don't need much plastic: 10 to 15% infill is plenty.")
    return made


def _join():
    makers.TEMPLATES["face_board"] = {
        "title": "Make-a-face board", "group": GROUP, "outputs": ["3d"], "build": face_board, "needs_folder": True,
        "about": "A feelings toy for ages 3 to 6 with a grown-up: a chunky lion, child, bear, cat or robot head with "
                 "shallow dips, and swap-in eyes, mouths, eyebrows and cheeks to make happy, sad, surprised, cross and "
                 "silly faces. Every eye fits either eye dip and every mouth the mouth dip. A mane, hair or hat plugs "
                 "into the top, and a tray keeps the spare pieces. Prints flat with no supports.",
        "fields": [CHOICE("head", "Whose face", "lion", {k: h["name"] for k, h in HEADS.items()}),
                   CHOICE("set", "How many feelings", "full", SETS),
                   CHOICE("size", "Board size", "big", {k: v["name"] for k, v in SIZES.items()}),
                   CHECK("tray", "A tray for the spare pieces", True)]}


_join()
