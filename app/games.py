"""The maker library, Batch 5: games and puzzles (the plan: articulator-plan-makers.md).

Name puzzles, tic tac toe, dice and classic jigsaws, all changeable. Fits use your printer's calibrated push-fit gap.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

from . import makers, puzzle, text2d
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, centred, extrude, only, rounded_rect, size_of, union

GROUP = "Games and puzzles"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold


def fit_gap(extra):
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


def spread_on_plate(shapes, bed, gap=4.0):
    """Moves that lay flat pieces out on the printer's plate without touching."""
    moves, _ = puzzle.layout(shapes, bed, gap)
    return moves


# ----------------------------------------------------------------------------
# Name puzzle: each letter of a name is a chunky piece that drops into its own spot in a tray
# ----------------------------------------------------------------------------
def name_puzzle(s, output, folder=None, bed=None):
    made = Made()
    name = "".join(ch for ch in str(s["text"]) if not ch.isspace())[:12]
    if not name:
        made.warnings.append("Type a name first.")
        return made
    h = s["letter_mm"]
    letters, x = [], 0.0
    for ch in name:
        cs = text2d.text_shape(ch, s["font"], h)
        if cs.is_empty():
            continue
        cs = makers.bolder(cs, s["weight"])
        b = cs.bounds()
        cs = cs.translate((x - b[0], 0))
        letters.append(cs)
        x += (b[2] - b[0]) + s["gap_mm"]
    if not letters:
        made.warnings.append("That font has none of those letters.")
        return made
    whole = centred(union(*letters))
    shift = np.array(whole.bounds()[:2]) - np.array(union(*letters).bounds()[:2])
    letters = [cs.translate(tuple(shift)) for cs in letters]
    border = s["border"]
    w, hh = size_of(whole)
    tray_outer = rounded_rect(w + 2 * border, hh + 2 * border, min(12.0, border * 1.5))
    gap = fit_gap(0.15) if output == "3d" else s["laser_gap"]
    pieces = [cs.offset(-gap, ROUND) for cs in letters]
    if output == "3d":
        thick, floor = s["thick"], s["floor"]
        depth = max(1.0, thick * s["lip_pct"] / 100)
        tray = makers.round_top(extrude(tray_outer, floor + depth) - extrude(union(*letters), depth + 1, floor), tray_outer, floor + depth, 0.8)
        made.add(s["tray_slot"], tray, "tray")
        knobs = []
        for i, pc in enumerate(pieces):
            body = makers.soft_extrude(pc, thick, 0.0, 0.8)
            made.add(s["letter_slot"] if i % 2 == 0 or not s["two_colours"] else s["letter2_slot"], body.translate((0, 0, floor)), f"letter {i + 1}")
            if s["knobs"]:
                # a little peg to grab, where the letter is thickest
                c = _thickest_spot(pc)
                knob = M.cylinder(s["knob_h"], 4.0, 4.0, 32).translate((c[0], c[1], thick)) + M.sphere(4.0, 32).scale((1, 1, 0.5)).translate((c[0], c[1], thick + s["knob_h"]))
                made.add(s["knob_slot"], knob.translate((0, 0, floor)), f"knob {i + 1}")
                knobs.append((i, knob))
        bed = bed or (256.0, 256.0, 256.0)
        moves = spread_on_plate(pieces, bed)
        objects = []
        for i, (pc, mv) in enumerate(zip(pieces, moves)):
            parts = [(s["letter_slot"] if i % 2 == 0 or not s["two_colours"] else s["letter2_slot"], extrude(pc, thick).translate((mv[0], mv[1], 0)), f"letter {i + 1}")]
            for j, kn in knobs:
                if j == i:
                    parts.append((s["knob_slot"], kn.translate((mv[0], mv[1], 0)), f"knob {i + 1}"))
            objects.append({"name": f"Letter {name[i] if i < len(name) else i + 1}", "parts": parts})
        made.plates = [{"id": "tray", "title": "Tray", "objects": [{"name": "Tray", "parts": [(s["tray_slot"], tray, "tray")]}]},
                       {"id": "letters", "title": "Letters", "objects": objects}]
        made.notes.append(f"{len(pieces)} letters, {thick:g} mm thick, each {gap:.2f} mm smaller all round than its spot so it drops in. "
                          "Print the tray and the letters from their own files.")
    else:
        made.cut(tray_outer)
        for pc in pieces:
            made.cut(pc)
        dx = size_of(tray_outer)[0] + 10
        made.cut(tray_outer.translate((dx, 0)))
        made.notes.append("Cut the first sheet: the frame and the letters together (the letters drop out of the frame). Cut the second "
                          "outline from another sheet and glue the frame on it for the tray's floor.")
    return made


def _thickest_spot(cs):
    """The point inside a flat shape furthest from its edge (where a knob fits best)."""
    best, k = None, 0.0
    b = cs.bounds()
    step = max(1.0, min(b[2] - b[0], b[3] - b[1]) / 30)
    while True:
        inner = cs.offset(-(k + step), ROUND)
        if inner.is_empty():
            break
        best, k = inner, k + step
    if best is None:
        bb = cs.bounds()
        return ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
    part = max(best.decompose(), key=lambda q: q.area())
    bb = part.bounds()
    return ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)


# ----------------------------------------------------------------------------
# Tic tac toe: a board and five pieces each
# ----------------------------------------------------------------------------
TTT_PIECES = {"xo": "X and O", "heartstar": "Hearts and stars", "initials": "Two initials", "snow": "Snowflakes and trees"}


def ttt_pair(kind, size, initials, font):
    if kind == "heartstar":
        return makers.heart(size, size * 0.9), makers.star(size, size, 5, 0.5)
    if kind == "snow":
        from .gifts import shape_of
        return makers.picture("snowflake", size).offset(0.6, ROUND), shape_of("tree", size)[0]
    if kind == "initials":
        a, b = (str(initials).replace(" ", "") + "AB")[:2]
        ca = centred(text2d.text_shape(a.upper(), font, size * 0.85))
        cb = centred(text2d.text_shape(b.upper(), font, size * 0.85))
        return ca.offset(0.8, ROUND), cb.offset(0.8, ROUND)
    t = size * 0.2
    x = union(CS.square((size * 1.15, t), True).rotate(45), CS.square((size * 1.15, t), True).rotate(-45))
    o = makers.circle(size) - makers.circle(size - 2 * t)
    return x.offset(0.5, ROUND).offset(-0.5, ROUND), o


def tic_tac_toe(s, output):
    made = Made()
    cell, line = s["cell"], s["line_w"]
    board_w = 3 * cell + 2 * s["border"]
    board = rounded_rect(board_w, board_w, s["border"] * 1.2)
    lines = union(*[CS.square((line, 3 * cell), True).translate((x, 0)) for x in (-cell / 2, cell / 2)],
                  *[CS.square((3 * cell, line), True).translate((0, y)) for y in (-cell / 2, cell / 2)])
    lines = lines.offset(line * 0.4, ROUND).offset(-line * 0.4, ROUND)
    size = cell * s["piece_pct"] / 100
    a, b = ttt_pair(s["pieces"], size, s["initials"], s["font"])
    if output == "3d":
        made.add(s["board_slot"], makers.soft_extrude(board, s["board_t"], 0.0, makers.soft_under(board, lines)), "board")
        made.add(s["line_slot"], makers.soft_extrude(lines, s["line_h"], s["board_t"], 0.4), "grid")
        x0 = board_w / 2 + size / 2 + 8
        for k in range(5):
            y = (k - 2) * (size + 5)
            made.add(s["a_slot"], makers.soft_extrude(a, s["piece_t"], 0.0, 0.8).translate((x0, y, 0)), f"piece A {k + 1}")
            made.add(s["b_slot"], makers.soft_extrude(b, s["piece_t"], 0.0, 0.8).translate((x0 + size + 6, y, 0)), f"piece B {k + 1}")
        made.notes.append("A board and five pieces each, in two colours.")
    else:
        made.cut(board)
        made.cut(lines, "engrave" if s["grid"] == "engrave" else "score")
        x0 = board_w / 2 + size / 2 + 8
        for k in range(5):
            y = (k - 2) * (size + 5)
            made.cut(a.translate((x0, y)))
            made.cut(b.translate((x0 + size + 6, y)))
        made.notes.append("The board and ten pieces. Paint or stain the two sets of pieces different colours.")
    return made


# ----------------------------------------------------------------------------
# Dice: a rounded cube with pips, numbers or your own words on each face
# ----------------------------------------------------------------------------
PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
        5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)], 6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)]}
# which number goes on which face so opposite faces add up to 7: (normal, number)
FACES = [((0, 0, 1), 1), ((0, 0, -1), 6), ((1, 0, 0), 2), ((-1, 0, 0), 5), ((0, 1, 0), 3), ((0, -1, 0), 4)]


def onto_face(flat, normal, size, depth):
    """A flat 2D mark turned into a solid cut `depth` mm into the face of a cube `size` mm across, centred on the origin."""
    solid = extrude(flat, depth + 1.0, -1.0 + 0.0).translate((0, 0, size / 2 - depth))
    n = tuple(normal)
    if n == (0, 0, -1):
        return solid.rotate((180, 0, 0))
    if n == (1, 0, 0):
        return solid.rotate((0, 90, 0))
    if n == (-1, 0, 0):
        return solid.rotate((0, -90, 0))
    if n == (0, 1, 0):
        return solid.rotate((-90, 0, 0))
    if n == (0, -1, 0):
        return solid.rotate((90, 0, 0))
    return solid


def dice(s, output):
    made = Made()
    size, r = s["size"], s["corner"]
    inner = size / 2 - r
    corners = [M.sphere(r, 32).translate((sx * inner, sy * inner, sz * inner)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] if r > 0 else []
    body = M.batch_hull(corners) if corners else M.cube((size, size, size), True)
    words = [ln.strip() for ln in str(s["text"]).replace("\r", "").split("\n")]
    marks = []
    for normal, number in FACES:
        if s["faces"] == "pips":
            pr = size * 0.09
            flat = union(*[CS.circle(pr, 32).translate((x * size * 0.26, y * size * 0.26)) for x, y in PIPS[number]])
        else:
            label = str(number) if s["faces"] == "numbers" else (words[number - 1] if number - 1 < len(words) and words[number - 1] else str(number))
            cs = makers.stacked(label, s["font"], 20.0, 2.0)
            from .gifts import fit_inside
            area = CS.square((size - 2 * r - 2, size - 2 * r - 2), True)
            flat = fit_inside(cs, area, (0, 0, size * 0.7, size * 0.6), 0.5, size * 0.55, 1)
            if label in ("6", "9"):                       # a line under 6 and 9 so you can tell them apart
                fb = flat.bounds()
                flat = union(flat, CS.square((size_of(flat)[0] * 0.8, size * 0.04), True).translate(((fb[0] + fb[2]) / 2, fb[1] - size * 0.05)))
        marks.append(onto_face(flat, normal, size, s["depth"]))
    cut = makers.union_solids(marks)
    die = body - cut
    die = die.translate((0, 0, size / 2))
    made.add(s["slot"], die, "die")
    if s["inlay"]:
        made.add(s["mark_slot"], (body ^ cut).translate((0, 0, size / 2)), "marks")
        made.notes.append("The marks are filled flush in a second colour.")
    if s["faces"] == "words":
        made.notes.append("Your words go on faces 1 to 6 in the order you typed them; opposite faces are 1-6, 2-5 and 3-4.")
    made.notes.append("Print it as it sits; a little corner rounding keeps it rolling fairly.")
    return made


# ----------------------------------------------------------------------------
# Classic jigsaw: knobbed pieces in a grid, with a frame if you like
# ----------------------------------------------------------------------------
def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _edge(p0, p1, sign, size, rng, n=14):
    """Every point along one edge from p0 to p1, both ends included. sign 0 = straight; +1 / -1 = a knob bulging to the
    left / right of the way the edge runs. `size` is the knob size as a share of the edge (about 0.1). The classic jigsaw
    knob: three smooth curves that pinch in to a neck and swell into a round head. The same edge is used, forwards and
    backwards, by the two pieces either side, so they always fit."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if sign == 0:
        return [tuple(p0), tuple(p1)]
    d = p1 - p0
    L = np.linalg.norm(d)
    u = d / L
    v = np.array([-u[1], u[0]]) * sign
    t = size
    j = 0.03
    a, b, c, dd, e = (rng.uniform(-j, j) for _ in range(5))
    q = [(0, 0), (0.2, a), (0.5 + b + dd, -t + c), (0.5 - t + b, t + c), (0.5 - 2 * t + b - dd, 3 * t + c),
         (0.5 + 2 * t + b - dd, 3 * t + c), (0.5 + t + b, t + c), (0.5 + b + dd, -t + c), (0.8, e), (1, 0)]
    P = [p0 + u * (x * L) + v * (y * L) for x, y in q]
    pts = np.vstack([_bezier(P[0], P[1], P[2], P[3], n)[:-1], _bezier(P[3], P[4], P[5], P[6], n * 2)[:-1], _bezier(P[6], P[7], P[8], P[9], n)])
    return [tuple(x) for x in pts]


def jigsaw(s, output):
    made = Made()
    cols, rows = int(s["cols"]), int(s["rows"])
    W, H = s["width"], s["height"]
    cw, ch = W / cols, H / rows
    knob = s["knob"] / 300.0                                   # the knob's size, as a share of the piece's shorter side
    seed = int(s["seed"])
    rng = random.Random(seed)
    X = [c * cw - W / 2 for c in range(cols + 1)]
    Y = [H / 2 - r * ch for r in range(rows + 1)]              # row 0 is at the top
    # each inside edge, worked out once: between rows (running left to right) and between columns (running bottom to top)
    hedge = {(r, c): _edge((X[c], Y[r + 1]), (X[c + 1], Y[r + 1]), rng.choice((-1, 1)), knob * min(cw, ch) / cw, random.Random(seed * 7919 + r * 101 + c))
             for r in range(rows - 1) for c in range(cols)}
    vedge = {(r, c): _edge((X[c + 1], Y[r + 1]), (X[c + 1], Y[r]), rng.choice((-1, 1)), knob * min(cw, ch) / ch, random.Random(seed * 104729 + r * 103 + c))
             for r in range(rows) for c in range(cols - 1)}
    pieces = []
    for r in range(rows):
        for c in range(cols):
            bl, br, tr, tl = (X[c], Y[r + 1]), (X[c + 1], Y[r + 1]), (X[c + 1], Y[r]), (X[c], Y[r])
            bottom = hedge[(r, c)] if r < rows - 1 else [bl, br]
            right = vedge[(r, c)] if c < cols - 1 else [br, tr]
            top = list(reversed(hedge[(r - 1, c)])) if r > 0 else [tr, tl]
            left = list(reversed(vedge[(r, c - 1)])) if c > 0 else [tl, bl]
            pts = bottom[:-1] + right[:-1] + top[:-1] + left[:-1]
            pieces.append(makers.poly(pts))
    gap = fit_gap(0.05) if output == "3d" else 0.0
    shrunk = [p.offset(-gap, ROUND) if gap else p for p in pieces]
    if output == "3d":
        bed = (256.0, 256.0, 256.0)
        if s["frame"]:
            frame = rounded_rect(W + 2 * s["frame_w"], H + 2 * s["frame_w"], 4)
            tray = makers.round_top_auto(extrude(frame, s["floor"] + s["thick"] * 0.75) - extrude(CS.square((W, H), True), s["thick"] + 1, s["floor"]), 0.6)
            made.add(s["frame_slot"], tray, "frame")
            for i, p in enumerate(shrunk):
                made.add(s["slot"], makers.soft_extrude(p, s["thick"], 0.0, 0.5).translate((0, 0, s["floor"])), f"piece {i + 1}")
            moves = spread_on_plate(shrunk, bed)
            made.plates = [{"id": "frame", "title": "Frame", "objects": [{"name": "Frame", "parts": [(s["frame_slot"], tray, "frame")]}]},
                           {"id": "pieces", "title": "Pieces", "objects": [{"name": f"Piece {i + 1}", "parts": [(s["slot"], makers.soft_extrude(p, s["thick"], 0.0, 0.5).translate((m[0], m[1], 0)), f"piece {i + 1}")]}
                                                                         for i, (p, m) in enumerate(zip(shrunk, moves))]}]
        else:
            for i, p in enumerate(shrunk):
                made.add(s["slot"], makers.soft_extrude(p, s["thick"], 0.0, 0.5), f"piece {i + 1}")
        made.notes.append(f"{cols * rows} pieces, each {gap:.2f} mm smaller all round so they fit together without forcing.")
    else:
        for p in pieces:
            made.cut(p)
        if s["frame"]:
            made.cut(rounded_rect(W + 2 * s["frame_w"], H + 2 * s["frame_w"], 4).translate((W + s["frame_w"] * 2 + 10, 0)))
        made.notes.append("Neighbouring pieces share a cut line: in LightBurn turn on \"Remove overlapping lines\" so each line is cut once. "
                          "Engrave or glue a picture on the sheet before cutting.")
    return made


# ----------------------------------------------------------------------------
# Flexi name: each letter a segment, joined to the next by a pin joint that prints already put together
# ----------------------------------------------------------------------------
def hinge_gap():
    from . import calibrate
    return float(calibrate.current().get("hinge", 0.25)) + 0.1


def flexi_name(s, output):
    made = Made()
    name = "".join(ch for ch in str(s["text"]) if not ch.isspace())[:12]
    if len(name) < 2:
        made.warnings.append("Type a name of at least two letters.")
        return made
    h, T, border = s["letter_mm"], s["thick"], s["border"]
    g = hinge_gap()
    # each letter on its own smooth outline, side by side with room to bend between them
    shapes, glyphs, x = [], [], 0.0
    for ch in name:
        cs = text2d.text_shape(ch, s["font"], h)
        if cs.is_empty():
            continue
        cs = makers.bolder(cs, s["weight"])
        body = makers.blob(cs, border)
        b = body.bounds()
        move = (x - b[0], -(b[1] + b[3]) / 2)
        shapes.append(body.translate(move))
        glyphs.append(cs.translate(move))
        x += (b[2] - b[0]) + s["space"]
    if len(shapes) < 2:
        made.warnings.append("That font has too few of those letters.")
        return made
    rt = min(h * 0.16, 6.0)                                     # the round joint between two letters
    rp, rh, cap = rt * 0.42, rt * 0.62, max(1.0, T * 0.18)
    h1 = (T - cap) * 0.42                                       # the left letter's half of the joint, on the bed
    solids = [extrude(sh, T) for sh in shapes]
    for i in range(len(shapes) - 1):
        a, b = shapes[i], shapes[i + 1]
        cx = (a.bounds()[2] + b.bounds()[0]) / 2
        R = CS.circle(rt, 48).translate((cx, 0))
        Rg = R.offset(g, ROUND)
        bar_a = CS.square((cx - a.bounds()[2] + rt * 2.2, rt * 1.4), True).translate(((a.bounds()[2] + cx) / 2 - rt * 0.6, 0))
        bar_b = CS.square((b.bounds()[0] - cx + rt * 2.2, rt * 1.4), True).translate(((b.bounds()[0] + cx) / 2 + rt * 0.6, 0))
        # the left letter: room cleared above its half for the right letter's tongue; its tongue, the pin and the pin's head
        A = solids[i] - extrude(Rg, T - h1 + 1, h1)
        A = A + extrude(union(R, bar_a ^ a.offset(rt, ROUND)), h1) + M.cylinder(T, rp, rp, 32).translate((cx, 0, 0)) + \
            M.cylinder(cap, rh, rh, 32).translate((cx, 0, T - cap))
        # the right letter: room cleared below for the left letter's tongue and round the pin and its head; its tongue round the pin
        B = solids[i + 1] - extrude(Rg, h1 + g, -0.01) - M.cylinder(T + 2, rp + g, rp + g, 32).translate((cx, 0, -1)) - \
            M.cylinder(cap + g + 1, rh + g, rh + g, 32).translate((cx, 0, T - cap - g))
        tongue = extrude(union(R, bar_b ^ b.offset(rt, ROUND)), (T - cap - g) - (h1 + g), h1 + g) - M.cylinder(T + 2, rp + g, rp + g, 32).translate((cx, 0, -1))
        B = B + tongue
        solids[i], solids[i + 1] = A, B
    joints = [CS.circle(rh + g + 0.8, 48).translate(((shapes[i].bounds()[2] + shapes[i + 1].bounds()[0]) / 2, 0)) for i in range(len(shapes) - 1)]
    keep_clear = union(*joints)
    for i, sol in enumerate(solids):
        made.add(s["slot"] if i % 2 == 0 or not s["two_colours"] else s["slot2"], sol, f"segment {i + 1}")
        letter = glyphs[i] - keep_clear                         # the letter stands up on its segment, clear of the joints
        made.add(s["letter_slot"], makers.soft_letters(letter, s["letter_t"], T), f"letter {i + 1}")
    made.notes.append(f"{len(shapes)} letters joined by pins that print already in place, with a {g:.2f} mm gap (your hinge gap plus "
                      "a little). Print a short name first to check the joints turn; after printing, wiggle each joint to free it.")
    return made


TEMPLATES = {
    "name_puzzle": {
        "title": "Name puzzle", "group": GROUP, "outputs": ["3d", "laser"], "build": name_puzzle, "needs_folder": True,
        "about": "A child's name as a puzzle: each letter is a chunky piece that drops into its own spot in a tray. Knobs to grab if you like.",
        "fields": [TEXT("MIA", label="Name"), FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 60, 25, 150), MM("weight", "Fatten the letters", 1.0, 0, 4, step=0.1),
                   MM("gap_mm", "Space between letters", 6, 2, 30), MM("border", "Tray border", 10, 4, 30),
                   only(MM("thick", "Letter thickness", 8, 3, 25), "3d"), only(F("lip_pct", "Tray depth (% of the letters)", "number", 75, min=20, max=100, step=5), "3d"),
                   only(MM("floor", "Tray floor", 2.4, 1.6, 6, step=0.2), "3d"), only(CHECK("knobs", "Knobs to grab (for little ones)", False), "3d"),
                   only(MM("knob_h", "Knob height", 8, 4, 20), "3d"), only(CHECK("two_colours", "Letters in two colours, turn about", True), "3d"),
                   only(MM("laser_gap", "Extra gap round each letter", 0, 0, 1, step=0.05), "laser"),
                   SLOT("tray_slot", "Tray colour", 1), SLOT("letter_slot", "Letter colour", 2), SLOT("letter2_slot", "Second letter colour", 6),
                   SLOT("knob_slot", "Knob colour", 4)]},
    "tic_tac_toe": {
        "title": "Tic tac toe", "group": GROUP, "outputs": ["3d", "laser"], "build": tic_tac_toe,
        "about": "A board and five pieces each: X and O, hearts and stars, snowflakes and trees, or two initials.",
        "fields": [CHOICE("pieces", "Pieces", "xo", TTT_PIECES), F("initials", "Initials (for initials pieces)", "text", "MB"), FONT("Fredoka Bold"),
                   MM("cell", "Square size", 40, 20, 80), MM("line_w", "Grid line width", 3, 1, 8, step=0.5), MM("border", "Border", 8, 3, 20),
                   F("piece_pct", "Piece size (% of a square)", "number", 75, min=40, max=95, step=5),
                   only(MM("board_t", "Board thickness", 3, 2, 8), "3d"), only(MM("line_h", "Grid stands up", 2, 0.6, 6), "3d"), only(MM("piece_t", "Piece thickness", 5, 2, 12), "3d"),
                   only(CHOICE("grid", "Grid", "score", {"score": "Scored lines", "engrave": "Engraved lines"}), "laser"),
                   SLOT("board_slot", "Board colour", 1), SLOT("line_slot", "Grid colour", 3), SLOT("a_slot", "First pieces colour", 2), SLOT("b_slot", "Second pieces colour", 6)]},
    "dice": {
        "title": "Dice", "group": GROUP, "outputs": ["3d"], "build": dice,
        "about": "A die with pips, numbers, or your own words on each face: chores, dinner ideas, family games. Rounded corners so it rolls fairly.",
        "fields": [CHOICE("faces", "Faces", "pips", {"pips": "Pips (dots)", "numbers": "Numbers", "words": "Your own words"}),
                   TEXT("Wash up\nDust\nTidy\nHoover\nWalk dog\nFree day", label="Words, one per face (for your own words)", lines=True), FONT("Fredoka Bold"),
                   MM("size", "Size", 25, 12, 60), MM("corner", "Corner rounding", 2.5, 0, 8, step=0.5), MM("depth", "How deep the marks go", 1, 0.4, 3, step=0.1),
                   CHECK("inlay", "Fill the marks in a second colour", True), SLOT("slot", "Die colour", 1), SLOT("mark_slot", "Marks colour", 3)]},
    "jigsaw": {
        "title": "Classic jigsaw", "group": GROUP, "outputs": ["3d", "laser"], "build": jigsaw,
        "about": "A classic jigsaw with knobbed pieces: choose the size and how many across and down, with a frame to build it in.",
        "fields": [MM("width", "Width", 150, 50, 400), MM("height", "Height", 100, 40, 400), F("cols", "Pieces across", "number", 5, min=2, max=20, step=1),
                   F("rows", "Pieces down", "number", 4, min=2, max=20, step=1), F("knob", "Knob size (%)", "number", 30, min=15, max=40, step=1),
                   F("seed", "Puzzle number (a different cut for each)", "number", 1, min=1, max=9999, step=1),
                   CHECK("frame", "A frame to build it in", True), MM("frame_w", "Frame width", 6, 3, 20),
                   only(MM("thick", "Piece thickness", 4, 2, 10), "3d"), only(MM("floor", "Frame floor", 2, 1.2, 5, step=0.2), "3d"),
                   SLOT("slot", "Pieces colour", 2), SLOT("frame_slot", "Frame colour", 1)]},
    "flexi_name": {
        "title": "Flexi name", "group": GROUP, "outputs": ["3d"], "build": flexi_name,
        "about": "A name that wiggles: each letter is a chunky segment joined to the next by a pin that prints already in place.",
        "fields": [TEXT("MAX", label="Name"), FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 30, 15, 80), MM("weight", "Fatten the letters", 0.6, 0, 3, step=0.1),
                   MM("border", "Outline round each letter", 2.5, 1, 6, step=0.5), MM("space", "Room to bend between letters", 4, 2, 10, step=0.5),
                   MM("thick", "Thickness", 6, 4, 12, step=0.5), MM("letter_t", "Letters stand up", 1.2, 0.4, 4, step=0.2),
                   CHECK("two_colours", "Segments in two colours, turn about", True),
                   SLOT("slot", "Segment colour", 2), SLOT("slot2", "Second segment colour", 6), SLOT("letter_slot", "Letters colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
