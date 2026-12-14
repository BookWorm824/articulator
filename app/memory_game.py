"""Pull-up memory game (Build list 41): a board of little mounds with a hole in each, a field of chunky pieces standing in
the holes, a hidden colour on the bottom of every piece, and a colour die.

  how it plays   roll the die, pull up one piece. If the colour on its bottom matches the die you keep it; if not, put it
                 back and remember where it was. When the board is empty, the most pieces wins.
  board          a flat plate with a low rim and one raised mound per hole (round rings or a tidy grid, 12 / 18 / 24
                 holes). The holes are deep, so the coloured tip is well out of sight when a piece is seated.
  pieces         turned, chunky things about 70 mm tall (carrots, mushrooms, daisies, rockets), all on the
                 same 18 mm peg. The first 6 mm of the peg is the hidden colour: a colour-change part that prints first.
  die            a 30 mm rounded cube with a round recess in every face, and six colour discs that push in (one disc
                 prints with each colour's plateful of pieces, so no print needs more than four colours).
  plates         the board alone; then one plate for each tip colour (its pieces, and its die disc), the die on the first.

Every piece prints standing on its peg, as it is used, with no supports. The holes use your push fit plus a little easy
play (never scaled), so pieces lift out easily. The colours are the theme's own (eight filament slots: board, body, six
tips); the brief is research/memory-game-art-direction.md.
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
BOARD, BODY = 1, 2
TIPS = (3, 4, 5, 6, 7, 8)
TIP_NAMES = ("red", "yellow", "green", "blue", "purple", "pink")
TIP_HEX = ("#E23D36", "#F7C92E", "#39A75A", "#2E6FDB", "#8656C9", "#F47FB0")
RED, YELLOW, GREEN = TIPS[0], TIPS[1], TIPS[2]

# sizes (mm), never scaled
PEG_R = 9.0               # every piece's peg (18 mm across: a steady foot to print on and to stand on)
TIP = 6.0                 # the hidden colour: the first 6 mm of the peg (30 layers of 0.2 mm)
HOLE_D = 16.0             # how deep the holes are (the tip's top is 10 mm below the mouth)
EASY = 0.25               # easy play added to your push fit (0.4 mm in all at the usual 0.15 push fit)
FLOOR = 2.0               # the board under each hole
PLATE = 8.0               # the board's flat plate
TOP = FLOOR + HOLE_D      # the top of each mound
MOUND_WALL = 3.4          # round each hole at the mound's top
MOUND_LEAN = 2.6          # how much wider a mound is at the plate than at its top
RIM_W, RIM_H = 4.0, 3.0   # the low rim round the board
PITCH = 38.0              # least distance between two holes (room for small fingers between the pieces)
EDGE = 23.0               # from the outermost holes to the board's edge
DIE = 30.0                # the colour die
DIE_R = 5.0               # its rounded corners
DISC_R, DISC_T = 9.5, 2.0  # the colour discs in the die's faces
DISC_SINK = 0.2           # how far a disc sits below the face (so the die rolls on its own faces)

SHAPES = {"round": "Round", "square": "Rounded rectangle", "flower": "Flower bed (round, scalloped edge)",
          "cloud": "Cloud (bumpy edge)"}
COUNTS = {"12": "12 pieces (2 of each colour): quick games, younger children",
          "18": "18 pieces (3 of each colour)", "24": "24 pieces (4 of each colour): harder to remember"}
RINGS = {12: [(3, 22.0), (9, 60.0)], 18: [(6, 38.0), (12, 76.0)], 24: [(3, 22.0), (9, 60.0), (12, 98.0)]}
GRIDS = {12: (4, 3), 18: (6, 3), 24: (6, 4)}

THEMES = {
    "carrots": {"name": "Carrots", "piece": "carrot", "board": ("#7A5238", "soil brown"), "body": ("#F28A2E", "carrot orange"),
                "accent": (GREEN, "the leafy tops")},
    "mushrooms": {"name": "Mushrooms", "piece": "mushroom", "board": ("#7C8B4A", "moss green"), "body": ("#F6ECD6", "cream"),
                  "accent": (RED, "the caps")},
    "flowers": {"name": "Daisies", "piece": "daisy", "board": ("#3F7D4E", "leaf green"), "body": ("#FBF7EE", "white"),
                "accent": (YELLOW, "the middles")},
    "rockets": {"name": "Rockets", "piece": "rocket", "board": ("#27324A", "night blue"), "body": ("#F2F1EC", "white"),
                "accent": (RED, "the nose cones and fins")},
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def turned(pts, seg=72):
    """A shape turned on a lathe: `pts` are (radius, height) round the outline, starting and ending on the middle line."""
    return M.revolve(makers.poly(pts), seg)


def arc(cr, cz, rr, rz, a0, a1, n=14):
    """Points along a quarter-round (or any part of an oval): centre (cr, cz), radii rr across and rz up, degrees a0 to a1."""
    return [(cr + rr * math.cos(math.radians(a)), cz + rz * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def peg_profile(to_r=PEG_R):
    """The start of every piece's outline: the foot with a small chamfer, and the straight peg to just above the hole."""
    return [(0.0, 0.0), (PEG_R - 0.8, 0.0), (PEG_R, 0.8), (to_r, HOLE_D + 0.5)]


def slab_z(z0, z1, size=200.0):
    return M.cube((size, size, z1 - z0), True).translate((0, 0, (z0 + z1) / 2))


def flat_plate(pts, t):
    """A flat fin drawn in (x, z), `t` thick, standing up in the x-z plane."""
    return extrude(makers.poly(pts), t, -t / 2).rotate((90, 0, 0))


def chamfered(cs, h, soft=1.5, chamfer=0.8):
    """A flat shape `h` tall on the bed: a 45 degree chamfer round the bottom, rounded over at the top."""
    k = 3
    base = makers.union_solids([extrude(cs.offset(-(chamfer - chamfer * i / k), ROUND), chamfer / k + 0.01, chamfer * i / k)
                                for i in range(k)])
    return base + makers.soft_extrude(cs, h - chamfer, chamfer, soft)


# ----------------------------------------------------------------------------
# The pieces: each returns (body solid, accent solid or None), standing on z = 0 on its peg
# ----------------------------------------------------------------------------
def _carrot():
    top_z = 57.0
    side = lambda z: PEG_R + (13.0 - PEG_R) * (z - HOLE_D - 0.5) / (50.0 - HOLE_D - 0.5)      # noqa: E731
    prof = peg_profile() + [(13.0, 50.0)] + arc(7.0, 50.0, 6.0, 7.0, 0, 90)[1:] + [(0.0, top_z)]
    body = turned(prof)
    for z in (25.0, 33.0, 41.0):                                   # three little growth rings
        r = side(z)
        body = body - turned([(r + 0.2, z - 1.0), (r - 0.8, z), (r + 0.2, z + 1.0)])
    lobes = makers.union(CS.circle(3.4, 48), *[CS.circle(3.0, 32).translate((3.4 * math.cos(a), 3.4 * math.sin(a)))
                                              for a in np.linspace(0, 2 * math.pi, 5, endpoint=False)])
    k, twist, h = 1.5, 30.0, 11.0
    tuft = lobes.extrude(h, 10, twist, (k, k)).translate((0, 0, top_z - 0.5))
    tuft = tuft + makers.soft_extrude(lobes.scale((k, k)).rotate(twist), 3.5, top_z - 0.5 + h - 0.01, 2.6, finish=False)
    return body - tuft, tuft


def _mushroom():
    split = 46.6
    dome = lambda t: (15.5 * math.cos(math.radians(t)), 48.0 + 22.0 * math.sin(math.radians(t)))   # noqa: E731
    prof = peg_profile() + [(7.5, 24.0), (7.5, 39.5), (14.7, 46.7)] + [dome(t) for t in np.linspace(0, 90, 20)]
    whole = turned(prof)
    cap = whole ^ slab_z(split, 100.0)
    spots = []
    for t, n, turn, r in ((24.0, 5, 0.0, 3.8), (58.0, 3, 36.0, 3.2)):
        rr, zz = dome(t)
        for k in range(n):
            a = math.radians(turn + 360.0 * k / n)
            spots.append(M.sphere(r, 32).translate((rr * math.cos(a), rr * math.sin(a), zz)))
    spots = makers.union_solids(spots) ^ cap
    return whole - (cap - spots), cap - spots


def _daisy():
    z0, z1, top = 48.0, 56.5, 63.0
    stem = turned(peg_profile() + [(6.5, 24.0), (6.5, z0 + 1.0), (0.0, z0 + 1.0)])
    petals = makers.union(CS.circle(9.5, 64), *[CS.circle(5.2, 40).translate((9.6 * math.cos(a), 9.6 * math.sin(a)))
                                               for a in np.linspace(0, 2 * math.pi, 7, endpoint=False)])
    petals = petals.offset(1.0, ROUND).offset(-1.0, ROUND)
    cup = extrude(petals, z1 - z0 + 0.01, z0) ^ turned([(0.0, z0), (6.5, z0), (6.5 + z1 - z0, z1 + 0.01), (0.0, z1 + 0.01)])
    head = makers.soft_extrude(petals, top - z1, z1, 2.6, finish=False)
    body = stem + cup + head
    middle = M.sphere(1.0, 48).scale((7.0, 7.0, 6.5)).translate((0, 0, top - 1.0)) - slab_z(0.0, top - 3.0)
    return body - middle, middle


def _rocket():
    split = 50.0
    prof = peg_profile() + [(11.5, 30.0), (11.5, 46.0)] + arc(0.0, 46.0, 11.5, 27.0, 0, 90, 20)[1:]
    whole = turned(prof)
    nose = whole ^ slab_z(split, 100.0)
    fin = flat_plate([(9.5, 19.0), (18.5, 28.0), (18.5, 35.0), (9.5, 46.0)], 3.6)
    fins = makers.union_solids([fin.rotate((0, 0, 90.0 + 120.0 * k)) for k in range(3)]) - whole
    window = M.cylinder(4.0, 3.6, 3.6, 40).rotate((90, 0, 0)).translate((0, -9.0, 39.0)) ^ whole
    ring = (M.cylinder(4.0, 5.4, 5.4, 40) - M.cylinder(5.0, 4.4, 4.4, 40).translate((0, 0, -0.5))).rotate((90, 0, 0)) \
        .translate((0, -10.9, 39.0)) ^ whole                       # a fine groove round the window
    accent = nose + fins + window
    return whole - nose - window - ring, accent


PIECES = {"carrots": _carrot, "mushrooms": _mushroom, "flowers": _daisy, "rockets": _rocket}


@functools.lru_cache(maxsize=None)
def piece(theme):
    """One piece standing on its peg: {"tip": solid (the first TIP mm), "body": solid, "accent": solid or None}."""
    body, accent = PIECES[theme]()
    low = slab_z(-1.0, TIP)
    return {"tip": body ^ low, "body": body - low, "accent": accent}


def piece_parts(theme, tip_slot):
    """[(slot, solid)] for one piece with its tip in filament `tip_slot`."""
    p = piece(theme)
    out = [(tip_slot, p["tip"]), (BODY, p["body"])]
    acc = THEMES[theme]["accent"]
    if p["accent"] is not None and acc:
        out.append((acc[0], p["accent"]))
    return out


def piece_whole(theme):
    p = piece(theme)
    return makers.union_solids([p["tip"], p["body"]] + ([p["accent"]] if p["accent"] is not None else []))


# ----------------------------------------------------------------------------
# The board
# ----------------------------------------------------------------------------
def holes_for(shape, n):
    """Where the holes are: [(x, y)], in tidy rings (round boards) or a grid."""
    if shape in ("round", "flower"):
        out = []
        for k, (count, r) in enumerate(RINGS[n]):
            turn = 90.0 + (180.0 / count if k % 2 else 0.0)
            out += [(r * math.cos(math.radians(turn + 360.0 * i / count)), r * math.sin(math.radians(turn + 360.0 * i / count)))
                    for i in range(count)]
        return out
    cols, rows = GRIDS[n]
    return [((c - (cols - 1) / 2) * PITCH, ((rows - 1) / 2 - r) * PITCH) for r in range(rows) for c in range(cols)]


def outline_for(shape, n):
    pts = holes_for(shape, n)
    if shape == "round":
        return CS.circle(RINGS[n][-1][1] + EDGE, 180)
    if shape == "square":
        cols, rows = GRIDS[n]
        return makers.rounded_rect((cols - 1) * PITCH + 2 * EDGE, (rows - 1) * PITCH + 2 * EDGE, EDGE)
    bumps = makers.union(*[CS.circle(EDGE, 72).translate(p) for p in pts])
    if shape == "flower":                                          # (the middle filled in, the scallops left round the edge)
        bumps = bumps + CS.circle(RINGS[n][-1][1], 120)
        return bumps.offset(5.0, ROUND).offset(-5.0, ROUND)
    return bumps.offset(9.0, ROUND).offset(-9.0, ROUND)           # cloud: soft bumps round the grid


def board(shape, n, gap):
    """The board as it prints and is used (on z = 0), and where its holes are."""
    pts = holes_for(shape, n)
    outline = outline_for(shape, n)
    hr = PEG_R + gap
    rt = hr + MOUND_WALL
    body = chamfered(outline, PLATE, soft=1.2)
    rim = outline - outline.offset(-RIM_W, ROUND)
    body = body + makers.soft_extrude(rim, PLATE + RIM_H, 0.0, 1.6) ^ chamfered(outline, PLATE + RIM_H + 1, soft=0.0)
    mound = turned([(0.0, PLATE - 1.0), (rt + MOUND_LEAN, PLATE - 1.0), (rt + MOUND_LEAN, PLATE), (rt, TOP - 1.6)]
                   + arc(rt - 1.6, TOP - 1.6, 1.6, 1.6, 0, 90, 8)[1:] + [(0.0, TOP)], 64)
    hole = M.cylinder(HOLE_D + 1.0, hr, hr, 64).translate((0, 0, FLOOR)) \
        + M.cylinder(1.2, hr, hr + 1.2, 64).translate((0, 0, TOP - 1.19))          # an eased mouth: pieces find their way in
    body = body + makers.union_solids([mound.translate((x, y, 0)) for x, y in pts])
    body = body - makers.union_solids([hole.translate((x, y, 0)) for x, y in pts])
    return body, pts, outline


# ----------------------------------------------------------------------------
# The colour die
# ----------------------------------------------------------------------------
DIE_FACES = [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]       # in the tip colours' order


def _to_face(solid, n):
    """A solid drawn on the top face (z up, centred on the cube's middle) turned onto the face with normal `n`."""
    turn = {(0, 0, 1): (0, 0, 0), (0, 0, -1): (180, 0, 0), (1, 0, 0): (0, 90, 0), (-1, 0, 0): (0, -90, 0),
            (0, 1, 0): (-90, 0, 0), (0, -1, 0): (90, 0, 0)}[tuple(n)]
    return solid.rotate(turn)


def die(fit):
    """The die as it prints (on z = 0): a rounded cube with a round recess in every face. The recess underneath has a
    pointed roof so it prints with no supports (the disc hides it)."""
    inner = DIE / 2 - DIE_R
    body = M.batch_hull([M.sphere(DIE_R, 32).translate((sx * inner, sy * inner, sz * inner))
                         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    r, d = DISC_R + fit, DISC_T + DISC_SINK
    cut = M.cylinder(d + 1.0, r, r, 64).translate((0, 0, DIE / 2 - d))
    for n in DIE_FACES:
        body = body - _to_face(cut, n)
    body = body - M.cylinder(r, r, 0.0, 64).translate((0, 0, -DIE / 2 + d - 0.01))
    return body.translate((0, 0, DIE / 2))


def disc():
    """A colour disc for a die face, as it prints (flat)."""
    return makers.soft_extrude(CS.circle(DISC_R, 64), DISC_T, 0.0, 0.5)


def disc_in_die(k):
    """Disc `k` (0-5) where it sits in the die (the die standing on z = 0)."""
    d = disc().translate((0, 0, DIE / 2 - DISC_T - DISC_SINK))
    return _to_face(d, DIE_FACES[k]).translate((0, 0, DIE / 2))


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def tip_order(n):
    """Which tip colour (0-5) the piece in each hole has: evenly split, mixed up the same way every time."""
    order = [k % 6 for k in range(n)]
    np.random.default_rng(41).shuffle(order)
    return order


def gap_now():
    from . import calibrate
    return float(calibrate.current()["fit"]) + EASY


def seated(theme, tip_slot, x, y):
    """A piece standing in the hole at (x, y): [(slot, solid)]."""
    return [(sl, sol.translate((x, y, FLOOR))) for sl, sol in piece_parts(theme, tip_slot)]


def _row(objects, spacing):
    """Lay objects ([(name, [(slot, solid)], width)]) out in tidy rows centred on the bed."""
    n = len(objects)
    cols = min(n, 4)
    out = []
    for k, (name, parts) in enumerate(objects):
        r, c = divmod(k, cols)
        in_row = min(cols, n - r * cols)
        x = (c - (in_row - 1) / 2) * spacing
        y = -r * spacing
        out.append({"name": name, "parts": [(sl, sol.translate((x, y, 0)), name) for sl, sol in parts]})
    return out


def memory_game(s, output, folder=None, bed=None):
    from . import calibrate, checks, repair
    made = makers.Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    gap = fit + EASY
    theme = s["theme"] if s["theme"] in THEMES else "carrots"
    shape = s["shape"] if s["shape"] in SHAPES else "round"
    n = int(s["count"]) if str(s["count"]) in COUNTS else 18
    th = THEMES[theme]
    each = n // 6
    with_die = bool(s["die"])
    one, many = th["piece"], th["name"].lower()

    brd, pts, outline = board(shape, n, gap)
    order = tip_order(n)

    # the plates: the board alone, then a plateful for each tip colour
    made.plates = [{"id": "board", "title": "Board", "objects": [{"name": "Board", "parts": [(BOARD, brd, "Board")]}]}]
    for k, slot in enumerate(TIPS):
        objs = [(f"{one.capitalize()} ({TIP_NAMES[k]} tip)", piece_parts(theme, slot)) for _ in range(each)]
        if with_die:
            objs.append((f"Die disc ({TIP_NAMES[k]})", [(slot, disc())]))
            if k == 0:
                objs.append(("Die", [(BODY, die(fit))]))
        made.plates.append({"id": f"tips_{TIP_NAMES[k]}", "title": f"{TIP_NAMES[k].capitalize()} tips",
                            "objects": _row(objs, PITCH + 6.0)})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]

    # the picture: every piece in its hole but one, which lies in front with its tip showing, beside the die
    shown = [(BOARD, brd, "Board")]
    front = min(range(n), key=lambda i: (round(pts[i][1], 1), abs(pts[i][0])))
    y_front = outline.bounds()[1]
    for i, (x, y) in enumerate(pts):
        slot = TIPS[order[i]]
        name = f"{one.capitalize()} ({TIP_NAMES[order[i]]} tip)"
        if i == front:
            for sl, sol in piece_parts(theme, slot):
                lying = sol.rotate((0, 90, 0)).rotate((0, 0, -25))
                shown.append((sl, lying, name))
            low = min(sol.bounding_box()[2] for sl, sol, nm in shown[-len(piece_parts(theme, slot)):])
            k0 = len(shown) - len(piece_parts(theme, slot))
            shown[k0:] = [(sl, sol.translate((-45.0, y_front - 30.0, -low)), nm) for sl, sol, nm in shown[k0:]]
        else:
            shown += [(sl, sol, name) for sl, sol in seated(theme, slot, x, y)]
    if with_die:
        at = (40.0, y_front - 32.0, 0.0)
        shown.append((BODY, die(fit).rotate((0, 0, 20)).translate(at), "Die"))
        shown += [(TIPS[k], disc_in_die(k).rotate((0, 0, 20)).translate(at), f"Die disc ({TIP_NAMES[k]})") for k in range(6)]
    made.preview = shown
    made.view = 0.55
    made.palette = [th["board"][0], th["body"][0]] + list(TIP_HEX)

    # sizes and checks
    ob = outline.bounds()
    bw, bd = ob[2] - ob[0], ob[3] - ob[1]
    if bw > bed[0] - 10 or bd > bed[1] - 10:
        made.warnings.append(f"The board is {bw:.0f} x {bd:.0f} mm, bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. "
                             "Choose fewer pieces.")
    tall = piece_whole(theme).bounding_box()[5]
    small = []
    if checks.fits_cylinder(repair.from_manifold(piece_whole(theme))[0])["fits"]:
        small.append(f"the {many}")
    if with_die:
        if checks.fits_cylinder(repair.from_manifold(die(fit))[0])["fits"]:
            small.append("the die")
        small.append("the six colour discs for the die (until they are glued in)")
    if small:
        # Only the loose discs (glued in before play) = a note: the Check step's own small-parts line already shows them.
        # The pieces or the die themselves fitting = a warning.
        (made.notes if len(small) == 1 and with_die else made.warnings).append(f"Size check: {', '.join(small)} fit the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, "
                             f"{checks.SMALL_DEEP:g} mm deep), the size used to judge choking hazards for children under 3. "
                             + ("Glue each disc into the die with a drop of superglue and let it set before play. " if with_die else "")
                             + "(A size check only, not a safety test: play together with a grown-up.)")
    if not any(many in t for t in small):
        made.notes.append(f"The {many} are {tall:.0f} mm tall, too long to fit inside the small-parts cylinder "
                          f"({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep). (A size check only, not a safety "
                          "test: play together with a grown-up.)")

    made.notes.append(f"How to play (2 to 4 players, about age 3 and up, with a grown-up): stand all {n} {many} in the holes. "
                      "Take turns: roll the colour die, then pull up one piece and look at the colour on its bottom. If it "
                      "matches the die, keep it. If not, show everyone, put it back in the same hole and try to remember "
                      "where it is. When the board is empty, whoever has the most pieces wins.")
    made.notes.append(f"What you get: the board with {n} holes, {n} {many} ({each} with each hidden colour: "
                      f"{', '.join(TIP_NAMES)})" + (", a colour die and its six colour discs." if with_die else "."))
    acc = th["accent"]
    made.notes.append(f"Colours: filament 1 {th['board'][1]} (the board), filament 2 {th['body'][1]} (the {many}"
                      + (" and the die" if with_die else "") + "), filaments 3 to 8 the six hidden colours ("
                      + ", ".join(TIP_NAMES) + ")."
                      + (f" {acc[1].capitalize()} use the {TIP_NAMES[TIPS.index(acc[0])]} filament too." if acc else ""))
    made.notes.append(f"How it prints, no supports: one plate for the board, then one plate for each hidden colour ({each} "
                      f"{many}" + (" and one die disc" if with_die else "") + f" a plate). Everything prints as it stands: the {many} "
                      f"upright on their pegs, so the first {TIP:g} mm is the hidden colour. No plate needs more than "
                      f"{3 if acc else 2} colours. A brim helps the tall pieces stay put.")
    made.notes.append(f"With a one-colour printer: start each plate in the hidden colour, add a pause at {TIP:g} mm (your slicer's "
                      "\"pause at height\" or \"change filament\"), and swap to the body colour there. It is one swap a "
                      "plate, because each plate has only one hidden colour. (We chose a colour change over push-in caps: "
                      "nothing small to glue, and no cap can come off in play.)"
                      + (" The tops then stay in the body colour, or paint them." if acc else ""))
    made.notes.append(f"The holes are your {fit:g} mm push fit plus {EASY:g} mm of easy play all round, so pieces lift straight "
                      f"out. They are {HOLE_D:g} mm deep: the coloured tip sits {HOLE_D - TIP:g} mm below the top of its mound, "
                      "out of sight." + (f" The die's discs push in with your {fit:g} mm push fit; add a drop of glue." if with_die else ""))
    made.notes.append("The board is solid-looking but doesn't need much plastic: 10 to 15% infill is plenty.")
    return made


def _join():
    makers.TEMPLATES["memory_game"] = {
        "title": "Pull-up memory game", "group": GROUP, "outputs": ["3d"], "build": memory_game, "needs_folder": True,
        "about": "A first memory game for ages 3 to 6: a board of little mounds with a carrot, mushroom, daisy or rocket "
                 "standing in each. Every piece hides a colour on its bottom: roll the colour die, pull one up, "
                 "and keep it if the colours match. Chunky pieces, no supports, printed a plateful per colour.",
        "fields": [CHOICE("theme", "Pieces", "carrots", {k: t["name"] for k, t in THEMES.items()}),
                   CHOICE("shape", "Board shape", "round", SHAPES),
                   CHOICE("count", "How many pieces", "18", COUNTS),
                   CHECK("die", "A colour die", True)]}


_join()
