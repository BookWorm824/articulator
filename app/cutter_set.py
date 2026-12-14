"""Matching cutter set (Reel 40, Build list 51): six cutters in one theme, each with a stamp that drops inside it and
presses the picture's lines into the dough, all the same height and style, sized to fit the same square, with a tray
that has a pocket shaped like each cutter.

  pictures  a ready theme (Christmas, winter, pets, nature, party) or six you choose from the picture library, and any
            of them can be your own line drawing instead.
  cutters   the cutter tool's open cutter (cutters.one_cutter): a flange you press on and a cutting wall with a fine edge.
  stamps    a flat plate the shape of the cutter, your printer's fit plus 0.3 mm smaller all round so it slides in, with
            the picture's lines raised on it: a stitched border like piped icing (the set's signature), and the picture's
            own little drawing (faces, buttons, garlands, ribbons, cuffs: the hero). Your drawings keep their own lines.
  tray      a flat tray with a pocket shaped like each cutter (0.6 mm room all round); the stamp sits inside its cutter.
            Too big for the bed, it is made as two or more trays.

The design brief (ChatGPT's art direction) is in research/cutter-set-art-direction.md.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, MM, F, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"

SLOTS = {"cutters": 1, "stamps": 2, "tray": 3, "knob": 4, "dough": 8}
SLIDE = 0.3            # the stamp is your push fit plus this much smaller all round, so it slides down inside the cutter
POCKET_ROOM = 0.6      # room all round a cutter in its tray pocket (mm, never scaled)
FLOOR = 2.4            # the tray's floor
POCKET = 4.0           # how deep each pocket is (the cutter's flange is 1.6 mm, so it sits right down in it)
DIVIDE = 3.0           # at least this much tray between two pockets, and round the outside
BORDER_IN = 3.0        # the stitched border's centre line is this far in from the stamp's edge
DASH, GAP = 2.6, 1.8   # the stitches

PICS = {"tree": "Christmas tree", "gingerbread": "Gingerbread person", "snowman": "Snowman", "star": "Star",
        "stocking": "Stocking", "bauble": "Bauble", "snowflake": "Snowflake", "mitten": "Mitten", "santa_hat": "Santa hat",
        "reindeer": "Reindeer", "bell": "Bell", "present": "Present", "angel": "Angel", "house": "House", "heart": "Heart",
        "cat": "Cat", "paw": "Paw", "butterfly": "Butterfly", "bow": "Bow", "flower": "Flower", "leaf": "Leaf", "sun": "Sun",
        "moon": "Moon", "rainbow": "Rainbow", "balloon": "Balloon", "crown": "Crown", "note": "Music note"}
THEMES = {"christmas": ("Christmas", ["tree", "gingerbread", "snowman", "star", "stocking", "bauble"]),
          "winter": ("Winter", ["snowflake", "mitten", "santa_hat", "reindeer", "bell", "present"]),
          "pets": ("Pets and love", ["cat", "paw", "heart", "bow", "butterfly", "house"]),
          "nature": ("Nature", ["flower", "leaf", "butterfly", "sun", "moon", "rainbow"]),
          "party": ("Party", ["balloon", "present", "crown", "star", "heart", "note"]),
          "pick": ("I'll choose each one (or use my own drawings)", None)}
BORDERS = {"stitched": "Stitched (dashes, like piped icing)", "solid": "A solid line", "none": "No border"}
MATERIALS = {"cookies": "Cookies (dough about 6 mm)", "clay": "Modelling clay (about 2 mm)"}

# Each picture's little drawing for its stamp, in mm for a 60 mm cutter, from the middle of its outline (scaled with the
# size; the lines themselves stay the printable width). ("dot", x, y, r), ("ring", x, y, r), ("line", [(x, y), ...]),
# ("arc", x, y, r, from degrees, to degrees), ("heart", x, y, size). "noborder": too narrow for a border inside.
_SMILE = (200, 340)
DETAILS = {
    "tree": ["noborder", ("line", [(-12, 14), (12, 19)]), ("line", [(-17, 1), (17, 7)]), ("line", [(-21, -13), (21, -7)]),
             ("dot", -4, 15.7, 1.7), ("dot", 5, 4.9, 1.7), ("dot", -6, -10.8, 1.7), ("dot", 7, -9, 1.7), ("star", 0, 23.5, 8)],
    "gingerbread": [("arc", -3.6, 21, 1.9, 20, 160), ("arc", 3.6, 21, 1.9, 20, 160), ("arc", 0, 20.5, 4.6, *_SMILE),
                    ("bow", 0, 12.5, 9), ("dot", 0, 4, 1.8), ("dot", 0, -4, 1.8),
                    ("line", [(-20, 6), (-18, 9), (-16, 6), (-14, 9)]), ("line", [(14, 9), (16, 6), (18, 9), (20, 6)])],
    "snowman": [("dot", -2.6, 10.5, 1.3), ("dot", 2.6, 10.5, 1.3), ("arc", 0, 9.5, 3.6, *_SMILE),
                ("line", [(-10, 1), (10, 1)]), ("line", [(4, 1), (6, -7)]), ("dot", 0, -9, 1.7), ("dot", 0, -16, 1.7), ("dot", 0, -23, 1.7)],
    "star": [("arc", -4.5, 2.5, 2.2, 20, 160), ("arc", 4.5, 2.5, 2.2, 20, 160), ("arc", 0, 0, 4.6, *_SMILE)]
            + [("line", [(13 * math.cos(a), 13 * math.sin(a) - 2), (19 * math.cos(a), 19 * math.sin(a) - 2)])
               for a in [math.radians(90 + 72 * k) for k in range(5)]],
    "stocking": [("line", [(-30, 15.5), (30, 15.5)]), ("leaf", -1, -1, 11, 30), ("leaf", 7, -1, 11, 150), ("dot", 1, -6, 1.6), ("dot", 4.5, -6.5, 1.6),
                 ("dot", 2.8, -9.5, 1.6), ("line", [(-24, -16), (-15, -27)])],
    "bauble": [("bow", 0, 13, 16), ("arc", 0, 22, 26, 235, 305), ("line", [(-30, -9), (30, -9)]),
               ("dot", -12, -18, 1.6), ("dot", 0, -20, 1.6), ("dot", 12, -18, 1.6)],
    "snowflake": ["noborder", ("line", [(0, 0), (0, 17)]), ("line", [(0, 0), (14.7, 8.5)]), ("line", [(0, 0), (14.7, -8.5)]),
                  ("line", [(0, 0), (0, -17)]), ("line", [(0, 0), (-14.7, -8.5)]), ("line", [(0, 0), (-14.7, 8.5)])],
    "mitten": [("line", [(-30, -14), (30, -14)]), ("heart", 4, 4, 13), ("line", [(-12, -22), (14, -22)])],
    "bell": [("line", [(-30, -14), (30, -14)]), ("dot", 0, 20, 2.0), ("arc", 0, -2, 9, 120, 160)],
    "present": [("line", [(0, -40), (0, 16)]), ("line", [(-40, -4), (40, -4)])],
    "angel": [("arc", -2.8, 19.5, 1.8, 200, 340), ("arc", 2.8, 19.5, 1.8, 200, 340), ("line", [(-30, -21), (30, -21)]),
              ("arc", -18, 2, 6, 100, 200), ("arc", 18, 2, 6, -20, 80)],
    "santa_hat": [("line", [(-40, -10), (40, -10)]), ("ring", 22, 0, 2.6), ("dot", -12, -17, 1.5), ("dot", 0, -17, 1.5),
                  ("dot", 12, -17, 1.5)],
    "reindeer": [("dot", -6, -7, 1.7), ("dot", 6, -7, 1.7), ("dot", 0, -15, 2.8), ("arc", 0, -16, 6, 215, 325)],
    "house": [("line", [(-11, -40), (-11, -14), (-3, -14), (-3, -40)]), ("dot", -5, -24, 1.0),
              ("line", [(6, -17), (6, -7), (16, -7), (16, -17), (6, -17)]), ("line", [(11, -17), (11, -7)]),
              ("line", [(6, -12), (16, -12)])],
    "heart": [("heart", 0, 2, 14)],
    "cat": [("dot", 0, -11, 1.8), ("arc", -2.4, -13, 2.4, 200, 340), ("arc", 2.4, -13, 2.4, 200, 340),
            ("line", [(-9, -12), (-20, -10)]), ("line", [(-9, -15), (-20, -17)]), ("line", [(9, -12), (20, -10)]),
            ("line", [(9, -15), (20, -17)])],
    "paw": ["noborder"],
    "butterfly": ["noown", ("line", [(0, -15), (0, 11)]), ("ring", -14, 9, 3.5), ("ring", 14, 9, 3.5), ("dot", -10, -12, 1.8), ("dot", 10, -12, 1.8)],
    "bow": ["noborder", ("dot", 0, 0, 2.2)],
    "flower": [("ring", 0, 0, 7)] + [("line", [(9 * math.cos(a), 9 * math.sin(a)), (19 * math.cos(a), 19 * math.sin(a))])
                                     for a in [math.radians(30 + 60 * k) for k in range(6)]],
    "leaf": ["noborder", ("line", [(0, -27), (0, 24)])] + [("line", [(0, y), (s * 5.5, y + 6)]) for y in (-14, -4, 6, 15) for s in (-1, 1)],
    "sun": [("ring", 0, 0, 12), ("dot", -4, 3, 1.5), ("dot", 4, 3, 1.5), ("arc", 0, 1, 5.5, *_SMILE)],
    "moon": [("arc", -15, 3, 2.4, 200, 340), ("arc", -14, -6, 3.5, 210, 330)],
    "rainbow": ["noborder", ("arc", 0, -15, 18.7, 0, 180), ("arc", 0, -15, 24.3, 0, 180)],
    "balloon": [("arc", 0, 6, 15, 110, 160)],
    "crown": [("line", [(-30, -12), (30, -12)]), ("dot", -12, -17, 1.8), ("dot", 0, -17, 1.8), ("dot", 12, -17, 1.8)],
    "note": ["noborder", ("ring", -9, -18.5, 4.2)],
}


# ----------------------------------------------------------------------------
# Lines
# ----------------------------------------------------------------------------
def stroke(points, w):
    """A line through the points, `w` mm wide, with round ends and joints."""
    pts = [tuple(map(float, p)) for p in points]
    r = w / 2
    dots = [CS.circle(r, 16).translate(p) for p in pts]
    if len(dots) == 1:
        return dots[0]
    return CS.batch_boolean([CS.batch_hull([a, b]) for a, b in zip(dots, dots[1:])], manifold3d.OpType.Add)


def _arc(x, y, r, a0, a1):
    n = max(3, int(abs(a1 - a0) / 8) + 1)
    return [(x + r * math.cos(math.radians(a)), y + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def detail_lines(kind, size, w):
    """The picture's own little drawing (DETAILS) at `size` mm, lines `w` mm wide."""
    k = size / 60.0
    out = []
    for el in DETAILS.get(kind, []):
        if isinstance(el, str):
            continue
        if el[0] == "dot":
            out.append(CS.circle(max(el[3] * k, w * 0.75), 24).translate((el[1] * k, el[2] * k)))
        elif el[0] == "ring":
            r = max(el[3] * k, w * 1.4)
            out.append(CS.circle(r + w / 2, 48).translate((el[1] * k, el[2] * k)) - CS.circle(r - w / 2, 48).translate((el[1] * k, el[2] * k)))
        elif el[0] == "line":
            out.append(stroke([(x * k, y * k) for x, y in el[1]], w))
        elif el[0] == "arc":
            out.append(stroke(_arc(el[1] * k, el[2] * k, el[3] * k, el[4], el[5]), w))
        elif el[0] == "star":
            st = makers.centred(makers.star(el[3] * k, el[3] * k, 5, 0.5)).translate((el[1] * k, el[2] * k))
            out.append(st.offset(w / 2, ROUND) - st.offset(-w / 2, ROUND))
        elif el[0] == "bow":                                      # two loops and a knot
            s, x, y = el[3] * k, el[1] * k, el[2] * k
            for side in (-1, 1):
                out.append(stroke([(x + side * 1.2, y), (x + side * s / 2, y + s * 0.28), (x + side * s / 2, y - s * 0.28),
                                   (x + side * 1.2, y)], w))
            out.append(CS.circle(max(1.3, s * 0.1), 24).translate((x, y)))
        elif el[0] == "leaf":                                     # a holly or plain leaf, drawn as its outline
            L = el[3] * k
            lf = CS.circle(0.5, 48).scale((L, L * 0.45)).rotate(el[4]).translate((el[1] * k, el[2] * k))
            out.append(lf.offset(w / 2, ROUND) - lf.offset(-w / 2, ROUND))
        elif el[0] == "heart":
            s = el[3] * k
            h = makers.centred(makers.heart(s, s * 0.9)).translate((el[1] * k, el[2] * k))
            out.append(h - h.offset(-w, ROUND))
    return makers.union(*out)


def border(stamp, w, kind="stitched"):
    """The set's signature: a line following the stamp's edge BORDER_IN mm in, stitched (dashes) or solid."""
    if kind == "none":
        return CS()
    path = stamp.offset(-BORDER_IN, ROUND, circular_segments=48)
    if path.is_empty():
        return CS()
    if kind == "solid":
        ring = path.offset(w / 2, ROUND) - path.offset(-w / 2, ROUND)
    else:
        dashes = []
        for q in path.to_polygons():
            q = np.asarray(q, dtype=float)
            if len(q) < 3:
                continue
            closed = np.vstack([q, q[:1]])
            seg = np.hypot(*np.diff(closed, axis=0).T)
            run = np.concatenate([[0.0], np.cumsum(seg)])
            total = run[-1]
            if total < 3 * (DASH + GAP):
                continue
            n = max(1, int(round(total / (DASH + GAP))))     # (a whole number of stitches round it: no short one where it meets)
            step = total / n
            for i in range(n):
                s0 = i * step
                s = np.linspace(s0, s0 + step * DASH / (DASH + GAP), 5)
                xs, ys = np.interp(s, run, closed[:, 0]), np.interp(s, run, closed[:, 1])
                dashes.append(stroke(list(zip(xs, ys)), w))
        ring = makers.union(*dashes)
    # (left out where the stamp is too narrow for it: it would run into the edge)
    return _tidy(ring ^ stamp.offset(-(BORDER_IN - w / 2 - 0.6), ROUND), w)


def _tidy(cs, w, least=None):
    """Bits of line too thin or too small to print or press are left out."""
    if cs.is_empty():
        return cs
    cs = cs.offset(-w * 0.3, ROUND).offset(w * 0.3, ROUND)
    least = least if least is not None else w * w * 1.2
    return makers.union(*[p for p in cs.decompose() if p.area() >= least])


# ----------------------------------------------------------------------------
# The pictures
# ----------------------------------------------------------------------------
def _outer(cs):
    """The shape's outside edge only (holes filled), joined into one piece if it was several (a paw's pads)."""
    from .cookie_roller import _signed_area
    fill = lambda c: makers.union(*[CS([p]) for p in c.to_polygons() if _signed_area(p) > 0])     # noqa: E731
    one = fill(cs)
    size = max(makers.size_of(cs))
    r = 0.0
    while len(one.decompose()) > 1 and r < size * 0.25:
        r += size * 0.02
        one = fill(cs.offset(r, ROUND, circular_segments=48).offset(-r, ROUND, circular_segments=48))
    return max(one.decompose(), key=lambda p: p.area())


def library_design(kind, size, w):
    """A library picture as (outline, its own lines), the outline `size` mm on its longest side, centred."""
    from . import cookie_roller
    cs = cookie_roller.motif(kind, size)
    outline = _outer(cs).offset(-1.5, ROUND).offset(1.5, ROUND)              # (soft inside corners: dough lets go)
    outline = max(outline.decompose(), key=lambda p: p.area())
    b = outline.bounds()
    k = size / max(makers.size_of(outline))
    move = lambda c: c.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)).scale((k, k))     # noqa: E731
    outline, cs = move(outline), move(cs)
    pieces = cs.decompose()
    if "noown" in DETAILS.get(kind, []):
        own = CS()
    elif len(pieces) > 1:                                          # (a paw's pads: each drawn a little inside itself)
        own = makers.union(*[p.offset(-2.4, ROUND) - p.offset(-2.4 - w, ROUND) for p in pieces])
    else:                                                          # (a cat's eyes, a bow's loops: the holes' edges)
        own = (cs.offset(w / 2, ROUND) - cs.offset(-w / 2, ROUND)) ^ outline.offset(-2.2, ROUND)
    lines = makers.union(own, detail_lines(kind, size, w))
    return outline, lines


def drawing_design(path, size, w, made):
    """Your own line drawing as (outline, lines), or None."""
    from . import cutters
    try:
        d = cutters.read_drawing(path, size, w, True)
    except ValueError as e:
        made.warnings.append(str(e))
        return None
    if d["outline"].is_empty():
        made.warnings.append("I couldn't find an outline in one of your drawings.")
        return None
    return d["outline"], d["lines"]


def stamp_lines(outline, lines, kind, w, fit, border_kind):
    """The stamp's flat shape (the outline, your fit plus SLIDE smaller all round) and the lines raised on it."""
    plate = outline.offset(-(fit + SLIDE), ROUND, circular_segments=64)
    plate = max(plate.decompose(), key=lambda p: p.area())
    own = lines
    rim = CS()
    if kind != "own" and "noborder" not in DETAILS.get(kind, []):
        rim = border(plate, w, border_kind)
        own = own ^ plate.offset(-(BORDER_IN + w / 2 + 1.0), ROUND)          # (the drawing keeps clear of the border)
    else:
        own = own ^ plate.offset(-1.2, ROUND)
    return plate, _tidy(makers.union(rim, _tidy(own, w)), w)


def chosen(s):
    """[(kind, label)] for the six pictures, in order."""
    if s["theme"] != "pick":
        return [(k, PICS[k]) for k in THEMES[s["theme"]][1]]
    out = []
    for i in range(1, 7):
        k = s[f"pic{i}"]
        if k == "none":
            continue
        out.append((k, "your drawing" if k == "own" else PICS.get(k, k)))
    return out


# ----------------------------------------------------------------------------
# The tray
# ----------------------------------------------------------------------------
def tray_grid(n, cell, bed):
    """How the pockets go: (per tray, columns, rows, how many trays), the most per tray that fits the bed."""
    lim_x, lim_y = bed[0] - 10, bed[1] - 10
    for per in range(n, 0, -1):
        best = None
        for cols in range(1, per + 1):
            rows = math.ceil(per / cols)
            W = cols * cell + (cols + 1) * DIVIDE
            D = rows * cell + (rows + 1) * DIVIDE
            fits = (W <= lim_x and D <= lim_y) or (D <= lim_x and W <= lim_y)
            if fits and (best is None or (abs(W - D * 1.5), W * D) < best[0]):
                best = ((abs(W - D * 1.5), W * D), cols, rows)
        if best is not None:
            return per, best[1], best[2], math.ceil(n / per)
    return 1, 1, 1, n


def tray(pockets, cols, rows, cell):
    """A flat tray with a pocket for each cutter. `pockets` are the pockets' flat shapes, centred. Returns the tray and
    where each pocket's middle is."""
    W = cols * cell + (cols + 1) * DIVIDE
    D = rows * cell + (rows + 1) * DIVIDE
    H = FLOOR + POCKET
    outline = makers.rounded_rect(W, D, min(12.0, cell * 0.2))
    body = makers.soft_extrude(outline, H, 0.0, 1.5)
    c = 0.8                                                       # a 45 degree chamfer round the bottom edge
    body = body ^ M.batch_hull([extrude(outline.offset(-c, ROUND), 0.01), extrude(outline, H + 1, c)])
    spots = []
    for i, p in enumerate(pockets):
        row, col = divmod(i, cols)
        x = -W / 2 + DIVIDE + cell / 2 + col * (cell + DIVIDE)
        y = D / 2 - DIVIDE - cell / 2 - row * (cell + DIVIDE)
        spots.append((x, y))
        at = p.translate((x, y))
        cut = extrude(at, POCKET + 1.0, FLOOR)
        for k in range(1, 4):                                     # an easy start round the pocket's mouth (widening upward)
            cut = cut + extrude(at.offset(0.6 * k / 3, ROUND), 0.6 / 3 + 0.01, H - 0.6 + 0.6 * (k - 1) / 3)
        body = body - cut
    return body, spots


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def _own_colours():
    """Until the set has its own line in palettes.json: Little Sprouts, coral cutters, butter stamps, sage tray."""
    from . import palettes
    pal = palettes.colours("little_sprouts")
    out = list(pal)
    for slot, k in {1: 2, 2: 5, 3: 4, 4: 1, 8: 0}.items():
        out[slot - 1] = pal[k]
    return out


def parts(s, made, folder=None, bed=(256.0, 256.0, 256.0)):
    """Every piece, each where it was made (cutters and stamps centred on the same spot, so a stamp sits in its cutter as
    made; each tray with where its pockets' middles are), and the items to put on the bed. None if nothing could be made."""
    from . import calibrate, cutters, puzzle
    fit = float(calibrate.current()["fit"])
    m = cutters.MATERIALS[s["material"]]
    size = float(s["size"])
    T = float(s["thick"]) if float(s["thick"]) > 0 else m["thick"]
    w = max(m["line"], 0.8)                                      # (clay: never under 0.8 mm, two nozzle lines)
    flip = lambda cs: cs.mirror((1, 0))                           # noqa: E731  (printed blade up, turned over to use)
    stamp_slot = SLOTS["stamps"] if s["two_colours"] else SLOTS["cutters"]
    picks = chosen(s)
    if not picks:
        picks = [("heart", PICS["heart"])]
        made.warnings.append("Choose at least one picture (a heart is shown for now).")
    designs = []                                                  # (name, outline, stamp plate, stamp lines), as the cookie reads
    for i, (kind, label) in enumerate(picks):
        if kind == "own":
            path = puzzle.picture_path(s.get(f"drawing{i + 1}") or "", folder) if s["theme"] == "pick" else None
            if path is None:
                made.warnings.append(f"I couldn't find drawing {i + 1}. Choose it again.")
                continue
            d = drawing_design(path, size, w, made)
            if d is None:
                continue
        else:
            d = library_design(kind, size, w)
        plate, lines = stamp_lines(d[0], d[1], kind, w, fit, s["border"])
        name = label if kind != "own" else f"drawing {i + 1}"
        designs.append((name, d[0], plate, lines))
    if not designs:
        return None
    items = []
    one = {"thick": T, "hole": False, "hole_mm": 3.0, "material": s["material"], "handle": False}
    cutters_made, flanges, stamps_made = [], [], []
    knob_thread = None
    for name, outline, plate, lines in designs:
        back, standing, flange, _ = cutters.one_cutter({**one, "make": "cutter"}, m, flip(outline), CS(), made, tag="x")
        cut = back + standing
        cutters_made.append(cut)
        flanges.append(flange)
        items.append({"id": f"Cutter ({name.lower()})", "solids": [cut], "qty": 1, "colored": [(SLOTS["cutters"], cut)]})
        if s["stamps"]:
            sb, ss, _, thread = cutters.one_cutter({**one, "make": "stamp", "handle": s["knob"], "handle_kind": "push"}, m,
                                                    flip(plate), flip(lines), made, tag="x")
            st = sb + ss if not ss.is_empty() else sb
            stamps_made.append(st)
            items.append({"id": f"Stamp ({name.lower()})", "solids": [st], "qty": 1, "colored": [(stamp_slot, st)]})
            if thread is not None:
                knob_thread = thread
            elif s["knob"]:
                made.notes.append(f"The {name.lower()} stamp is too small for the knob: press it with your fingers.")
    if knob_thread is not None:
        knob, _ = cutters.handle(knob_thread[0], knob_thread[1], knob_thread[2], fit)
        items.append({"id": "Stamp knob", "solids": [knob], "qty": 1, "colored": [(SLOTS["knob"], knob)]})

    # the tray (or trays)
    trays, spots_all = [], []
    if s["tray"]:
        pockets = [f.offset(POCKET_ROOM, ROUND, circular_segments=64) for f in flanges]
        cell = max(max(makers.size_of(p)) for p in pockets)
        per, cols, rows, count = tray_grid(len(pockets), cell, bed)
        for t in range(count):
            mine = pockets[t * per:(t + 1) * per]
            body, spots = tray(mine, cols, math.ceil(len(mine) / cols), cell)
            trays.append(body)
            spots_all.append(spots)
            tid = "Storage tray" if count == 1 else f"Storage tray {t + 1}"
            items.append({"id": tid, "solids": [body], "qty": 1, "colored": [(SLOTS["tray"], body)]})
        if count > 1:
            made.notes.append(f"The tray would be bigger than your printer's bed, so it's made as {count} trays.")
    return {"designs": designs, "cutters": cutters_made, "flanges": flanges, "stamps": stamps_made, "trays": trays,
            "spots": spots_all, "items": items, "knob": knob_thread, "fit": fit, "m": m, "size": size, "T": T,
            "stamp_slot": stamp_slot}


def cutter_set(s, output, folder=None, bed=None):
    from . import project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    got = parts(s, made, folder, bed)
    if got is None:
        return made
    designs, cutters_made, stamps_made, trays, spots_all, items = (got[k] for k in ("designs", "cutters", "stamps", "trays", "spots", "items"))
    knob_thread, fit, m, size, T, stamp_slot = (got[k] for k in ("knob", "fit", "m", "size", "T", "stamp_slot"))
    shown = []

    plates = project.pack(items, bed, tidy_turn=False)
    made.plates = [{"id": f"plate{k + 1}", "title": f"Plate {k + 1}",
                    "objects": [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]}
                   for k, pl in enumerate(plates)]
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make the cutters smaller.")

    # what it looks like: the trays filled (each cutter in its pocket, its stamp inside it), stamped cookies in front
    x0 = 0.0
    front = 0.0
    if trays:
        total = sum(t.bounding_box()[3] - t.bounding_box()[0] for t in trays) + 12 * (len(trays) - 1)
        x0 = -total / 2
        n = 0
        for body, spots in zip(trays, spots_all):
            b = body.bounding_box()
            dx = x0 - b[0]
            shown.append((SLOTS["tray"], body.translate((dx, 0, 0)), "Storage tray"))
            for (x, y) in spots:
                shown.append((SLOTS["cutters"], cutters_made[n].translate((x + dx, y, FLOOR)), "Cutter"))
                if stamps_made:
                    shown.append((stamp_slot, stamps_made[n].translate((x + dx, y, FLOOR)), "Stamp"))
                n += 1
            x0 += b[3] - b[0] + 12
            front = min(front, b[1])
    else:
        step = size + 2 * (m["wall"] + m["lip"]) + 8
        for n, cut in enumerate(cutters_made):
            x = (n - (len(cutters_made) - 1) / 2) * step
            shown.append((SLOTS["cutters"], cut.translate((x, step / 2, 0)), "Cutter"))
            if stamps_made:
                shown.append((stamp_slot, stamps_made[n].translate((x, -step / 2, 0)), "Stamp"))
        front = -step
    per_row = min(len(designs), 6 if size <= 60 else 4)
    step = size + 10
    for n, (name, outline, plate, lines) in enumerate(designs):     # the cookies, the right way round, the lines pressed in
        row, col = divmod(n, per_row)
        in_row = min(per_row, len(designs) - row * per_row)
        x = (col - (in_row - 1) / 2) * step
        y = front - 12 - size / 2 - row * step
        dough = makers.soft_extrude(outline, T, 0.0, 1.2)
        if s["stamps"]:
            dough = dough - extrude(lines, T, T - min(m["press"] * T / m["thick"], T * 0.6) * 0.8)
        shown.append((SLOTS["dough"], dough.translate((x, y, 0)), "cookie (not printed)"))
    made.preview = shown
    made.view = 0.3
    if "palette" not in s:
        made.palette = _own_colours()

    # what to say
    H = max(m["open_h"], T + 6.0)
    names = ", ".join(n for n, *_ in designs)
    made.notes.insert(0, f"{len(designs)} matching cutters ({names}), each fitting a {size:g} mm square and all {H:g} mm tall"
                      + (", each with a stamp that drops inside it." if s["stamps"] else "."))
    if s["stamps"]:
        made.notes.append(f"Each stamp is {fit + SLIDE:.2f} mm smaller all round than its cutter (your printer's fit plus {SLIDE:g} mm), "
                          "so it slides in. Cut, leave the cutter where it is, press the stamp down inside it, then lift the cutter "
                          "off while the stamp holds the " + ("dough" if s["material"] == "cookies" else "clay") + " down.")
        made.notes.append("The pictures are back to front on the stamps, so they come out the right way round. The pressed lines "
                          "make good guides for piping icing.")
    if s["knob"] and knob_thread is not None:
        made.notes.append("One knob fits every stamp: its square peg pushes into the back (your printer's push fit) and pulls out again.")
    if trays:
        made.notes.append(f"Each cutter sits in its own pocket in the tray ({POCKET_ROOM:g} mm of room all round), blade up, with its "
                          "stamp inside it.")
    made.notes.append("Print the cutters flat side down and blade up, the stamps flat side down and lines up, and the tray flat: no "
                      "supports. 0.16 mm layers make the lines crisper.")
    if s["material"] == "cookies":
        made.notes.append("For food, use a filament sold as food-safe, wash by hand in lukewarm water before use, don't soak, and keep "
                          "it out of the dishwasher and away from heat. Printed layer lines can hold dough: replace worn pieces.")
    return made


def _join():
    pics = {**PICS, "own": "My own drawing"}
    fields = [CHOICE("theme", "Pictures", "christmas", {k: v[0] for k, v in THEMES.items()})]
    for i in range(1, 7):
        default = THEMES["christmas"][1][i - 1]
        fields.append(when(CHOICE(f"pic{i}", f"Picture {i}", default, pics if i == 1 else {"none": "None", **pics}), theme=["pick"]))
        fields.append(when(F(f"drawing{i}", f"Drawing {i} (black lines on white)", "picture", "sample:bear"), **{f"pic{i}": ["own"]}))
    fields += [MM("size", "Size of each cutter (longest side)", 60, 35, 100),
               CHOICE("material", "What you're cutting", "cookies", MATERIALS),
               MM("thick", "Dough or clay thickness (0 = the usual)", 0, 0, 12, step=0.5),
               CHECK("stamps", "A stamp for each cutter (presses the picture's lines in)", True),
               when(CHOICE("border", "Border line on the stamps", "stitched", BORDERS), stamps=[True]),
               when(CHECK("two_colours", "Stamps in a second colour", True), stamps=[True]),
               when(CHECK("knob", "A push-in knob for pressing the stamps (one fits them all)", False), stamps=[True]),
               CHECK("tray", "A storage tray with a pocket for each cutter", True)]
    makers.TEMPLATES["cutter_set"] = {
        "title": "Matching cutter set", "group": GROUP, "outputs": ["3d"], "build": cutter_set, "needs_folder": True,
        "about": "Six matching cutters in one theme, made in one go: each has a stamp that drops inside it and presses the "
                 "picture's lines into the dough, all the same height and size, with a tray that has a pocket for each. Pick a "
                 "theme, or choose each picture (your own drawings too). Prints with no supports.",
        "fields": fields}


_join()
