"""The maker library: a box with a hinged lid, a maze gift box, and moulds (Batch 3 and 7 leftovers).

- Hinged box: the box and lid print side by side, already joined by a hinge (cone pins, no supports).
- Maze box: a gift box that only opens by steering a hidden peg through a maze on the inside part.
- Mould maker: a mould for soap, resin, wax or plaster: straight into the print, or a master to pour silicone round.

Every moving gap comes from your printer's calibrated gaps and never scales with the size.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

from . import makers
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, extrude, union

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
ADD = manifold3d.OpType.Add


def moving_gap(extra=0.15):
    from . import calibrate
    return float(calibrate.current().get("hinge", 0.25)) + extra


def fit_gap(extra=0.0):
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


def along_x(solid_along_z):
    """Turn something built along z so it points along +x."""
    return solid_along_z.rotate((0, 90, 0))


def flip_about(solid, z):
    """Turn a part over, end for end, round a line along x at height z (how the lid swings on its hinge)."""
    return solid.translate((0, 0, -z)).rotate((180, 0, 0)).translate((0, 0, z))


def words_in(text, font, w, h, biggest=14):
    from .gifts import fit_inside, line_count
    if not str(text).strip():
        return CS()
    cs = makers.stacked(text, font, 20.0, 2.4)
    return fit_inside(cs, makers.rounded_rect(w, h, 3), (0, 0, w, h), 1.0, biggest, line_count(text))


# ----------------------------------------------------------------------------
# Hinged box
# ----------------------------------------------------------------------------
KNUCKLE_R = 3.5          # the hinge's size: fixed, it never grows with the box


def hinged_parts(s, inside=None):
    """The box and lid, printed open side by side (lid upside down behind the box), plus the hinge angle line height,
    the lid's name inlay and the lid in its closed position (for checking). Give `inside` a dict to have it filled with
    the dividers' details (see box_inside)."""
    g = moving_gap()
    fit = fit_gap(0.1)
    wall, floor = s["wall"], 2.0
    iw, idp = s["width"], s["depth"]
    ih = max(s["height"], 2 * (2 * KNUCKLE_R + g + 0.2 - floor))
    Wo, Do = iw + 2 * wall, idp + 2 * wall
    h = ih / 2 + floor
    r = KNUCKLE_R
    cr = min(s["corner"], min(Wo, Do) / 2 - 1)
    yc = -(r + g) - Do / 2
    outer = makers.rounded_rect(Wo, Do, cr).translate((0, yc))
    inner = makers.rounded_rect(iw, idp, max(cr - wall, 0.5)).translate((0, yc))
    box = extrude(outer, h) - extrude(inner, h + 1, floor)
    # the lid, built closed on top of the box, then swung open on the hinge line
    lid = extrude(outer, h, h) - extrude(inner, h - floor + 1, h - 1)
    lip_h = 3.0
    lip_o = makers.rounded_rect(iw - 2 * fit, idp - 2 * fit, max(cr - wall - fit, 0.5)).translate((0, yc))
    lip_i = makers.rounded_rect(iw - 2 * fit - 2.4, idp - 2 * fit - 2.4, max(cr - wall - fit - 1.2, 0.5)).translate((0, yc))
    lid = lid + extrude(lip_o - lip_i, lip_h + 0.5, h - lip_h)
    # the dividers, rails and finger scoops inside (they stay clear of the lid's rim, which tucks into the box)
    if "divider" in s:
        ins = box_inside(s, inner, iw, idp, yc, floor, h, (lip_o - lip_i), h - lip_h)
    else:                                                 # other tools that borrow this box (the card box) have no dividers
        ins = {"add": M(), "plates": [], "xs": [], "ys": [], "lines": [], "warnings": [], "cells": []}
    if inside is not None:
        inside.update(ins)
    if not ins["add"].is_empty():
        box = box + ins["add"]
    name =words_in(s["text"], s["font"], iw - 4, idp - 4, s["letter_mm"]).translate((0, yc)) if s["text"].strip() else CS()
    name_solid = M()
    if not name.is_empty():
        name_solid = extrude(name, 0.6, 2 * h - 0.6)
        lid = lid - name_solid
    # the hinge: five knuckles along the back, box-lid-box-lid-box, with cone pins (they print without support)
    Lh = Wo - 2 * (cr + 2)
    seg = (Lh - 4 * g) / 5
    rc = r * 0.55
    sock = rc + g * 1.414
    x0 = -Lh / 2

    def knuckle(xa, xb, side):
        # side -1: joined to the box (y < 0); +1: joined to the lid, which lies open behind (y > 0)
        cyl = along_x(M.cylinder(xb - xa, r, r, 48)).translate((xa, 0, h))
        yw = side * (r + g + 0.6)
        block = M.cube((xb - xa, r + g + 0.6, r)).translate((xa, min(0, yw), h - r))
        return cyl + block + _brace(xa, xb, yw, h, r, g)

    box_k, lid_k = [], []
    for k in range(5):
        xa = x0 + k * (seg + g)
        xb = xa + seg
        (box_k if k % 2 == 0 else lid_k).append((xa, xb))
    box_parts = [box] + [knuckle(xa, xb, -1) for xa, xb in box_k]
    lid_open = flip_about(lid, h)
    lid_parts = [lid_open] + [knuckle(xa, xb, 1) for xa, xb in lid_k]
    box = M.batch_boolean(box_parts, ADD)
    lid_open = M.batch_boolean(lid_parts, ADD)
    pins, sockets = [], []
    for xa, xb in box_k:
        for face, direction in ((xb, 1), (xa, -1)):
            if x0 < face + direction * 1 < x0 + Lh:          # a lid knuckle on that side
                cone = M.cylinder(rc, rc, 0.01, 32)
                pin = along_x(cone)
                sk = along_x(M.cylinder(sock, sock, 0.01, 32))
                if direction < 0:
                    pin, sk = pin.mirror((1, 0, 0)), sk.mirror((1, 0, 0))
                pins.append(pin.translate((face - direction * 0.01, 0, h)))
                sockets.append(sk.translate((face, 0, h)))
    box = M.batch_boolean([box] + pins, ADD)
    lid_open = lid_open - M.batch_boolean(sockets, ADD)
    name_open = flip_about(name_solid, h) if not name.is_empty() else M()
    return box, lid_open, name_open, h, g


RAIL = 1.2               # the little rails on the walls that hold a slide-in divider: 1.2 mm wide, 1.2 mm out from the wall
DIVIDER_KINDS = {"printed": "Printed in the box", "slot": "Printed flat, slide into slots"}


def box_inside(s, inner, iw, idp, yc, floor, h, lip, lip_z):
    """Dividers (printed in, or flat plates that slide into rails on the walls), with finger scoops at the front of each
    compartment. `inner` is the inside outline, `lip` the lid's rim (a flat ring) that comes down into the box to
    `lip_z` when it is shut. Returns {"add": what joins the box, "plates": [(name, standing in place, laid flat)],
    "xs", "ys": the dividers' spots, "lines": the hint for the page's drag handles, "warnings", "cells": (cx, cy)}."""
    from . import boxes
    t = float(s["divider"])
    slot = s["div_kind"] == "slot"
    sg = fit_gap(0.025)                                   # a slide-in divider's play each side (0.175 mm on the usual fit)
    smallest = 10.0                                       # room for a finger
    xs, wx = boxes.divider_spots(s["dividers_x"], s["cols"], iw, t, smallest)
    ys, wy = boxes.divider_spots(s["dividers_y"], s["rows"], idp, t, smallest)
    x0, y0 = -iw / 2, yc - idp / 2                        # the inside's left and front
    top = h - 0.5                                         # the dividers' top: just under the lid when it is shut,
    low = lip_z - 0.5                                     # and lower where the lid's rim tucks in along the walls
    clear = extrude(lip.offset(0.4, ROUND), h, low)
    tall = top - floor + 1
    reach = extrude(inner.offset(0.6, ROUND), tall, floor - 1)     # up to (and a little into) the walls
    room = extrude(inner.offset(-sg, ROUND), tall, floor)          # a slide-in plate stops just short of the walls
    BIG = 2 * (iw + idp) + 50

    def slab(axis, p, w, z0=floor - 0.5, z1=top):
        if axis == 0:
            return M.cube((w, BIG, z1 - z0)).translate((x0 + p - w / 2, yc - BIG / 2, z0))
        return M.cube((BIG, w, z1 - z0)).translate((-BIG / 2, y0 + p - w / 2, z0))

    out = {"xs": xs, "ys": ys, "warnings": wx + wy, "plates": [], "add": M(),
           "cells": (boxes.cells_between(xs, iw, t), boxes.cells_between(ys, idp, t))}
    add = []
    mid = (floor + top) / 2
    if not slot:
        for axis, spots in ((0, xs), (1, ys)):
            for p in spots:
                add.append(slab(axis, p, t) ^ reach)
    else:
        ring = extrude(inner.offset(0.6, ROUND) - inner.offset(-RAIL, ROUND), low - floor + 0.5, floor - 0.5)
        n = 0
        for axis, spots, others in ((0, xs, ys), (1, ys, xs)):
            for p in spots:
                for side in (-1, 1):                      # a rail each side of the plate, along every wall it meets
                    add.append(slab(axis, p + side * (t / 2 + sg + RAIL / 2), RAIL, floor - 0.5, low) ^ ring)
                plate = slab(axis, p, t, floor, top) ^ room
                for q in others:                          # where the plates cross, they slot together half way
                    w = t + 2 * sg
                    if axis == 0:                         # across-plates: slots from the top
                        cut = M.cube((t + 2, w, top)).translate((x0 + p - t / 2 - 1, y0 + q - w / 2, mid - 0.2))
                    else:                                 # front-to-back plates: slots from the bottom
                        cut = M.cube((w, t + 2, mid + 0.2 - floor + 1)).translate((x0 + q - w / 2, y0 + p - t / 2 - 1, floor - 1))
                    plate = plate - cut
                plate = plate - clear
                n += 1
                out["plates"].append((f"divider {n}", plate, _lay_flat(plate, axis)))
    if s["scoop"]:
        cy = out["cells"][1]
        rmax = min(14.0, low - floor - 0.5)
        for (a, b) in cy:
            r = min(rmax, (b - a) * 0.45)
            if r < 2:
                continue
            gap = slot and a > 0                          # (in front of a slide-in plate: leave its play)
            ya = y0 + a + (sg if gap else 0)
            # a quarter round filling the corner between the floor and the compartment's front: no overhang, things slide out
            sq = M.cube((BIG, r + (0 if gap else 0.3), r + 0.3)).translate((-BIG / 2, ya - (0 if gap else 0.3), floor - 0.3))
            cyl = along_x(M.cylinder(BIG + 2, r, r, 64)).translate((-BIG / 2 - 1, ya + r, floor + r))
            fillet = (sq - cyl) ^ reach
            if slot:                                      # a gap where each across-plate stands
                for p in xs:
                    fillet = fillet - slab(0, p, t + 2 * sg, floor - 1, top)
            add.append(fillet)
    if add:
        out["add"] = M.batch_boolean(add, ADD) - clear
    out["lines"] = [
        {"key": "dividers_x", "count_key": "cols", "axis": 0, "zero": x0, "span": iw, "thick": t, "smallest": smallest,
         "spots": xs, "across": (y0, y0 + idp), "top": top},
        {"key": "dividers_y", "count_key": "rows", "axis": 1, "zero": y0, "span": idp, "thick": t, "smallest": smallest,
         "spots": ys, "across": (x0, x0 + iw), "top": top}]
    return out


def _lay_flat(plate, axis):
    """A divider plate, standing as it sits in the box, laid flat on its side for printing (centred, on the bed)."""
    flat = plate.rotate((0, 90, 0)).rotate((0, 0, 90)) if axis == 0 else plate.rotate((90, 0, 0))
    b = flat.bounding_box()
    return flat.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


def _brace(xa, xb, yw, h, r, g):
    """A 45 degree brace under a knuckle (so it prints without support): a triangle in the y-z plane, run along x."""
    tri = makers.poly([(0, h - r), (yw, h - r), (yw, h - r - abs(yw))])
    if tri.area() < 1e-6:
        tri = makers.poly([(yw, h - r - abs(yw)), (yw, h - r), (0, h - r)])
    return tri.extrude(xb - xa).rotate((90, 0, 90)).translate((xa, 0, 0))


def hinged_box(s, output):
    from . import boxes
    made = Made()
    ins = {}
    box, lid, name, h, g = hinged_parts(s, ins)
    made.add(s["box_slot"], box, "box")
    made.add(s["lid_slot"], lid, "lid")
    made.add(s["text_slot"], name, "name")
    made.warnings += ins["warnings"]
    if ins["plates"]:
        # the slide-in dividers print flat in a row in front of the box; the picture shows them slotted in
        bb = box.bounding_box()
        y = bb[1] - 6
        made.preview = list(made.solids)
        for title, standing, flat in ins["plates"]:
            fb = flat.bounding_box()
            made.add(s["div_slot"], flat.translate((0, y - fb[4], 0)), title)
            made.preview.append((s["div_slot"], standing, title + " (shown slotted in)"))
            y -= (fb[4] - fb[1]) + 4
    cx, cy = ins["cells"]
    if len(cx) * len(cy) > 1:
        made.notes.append(boxes.compartment_words(cx, cy))
        if ins["plates"]:
            made.notes.append(f"The {len(ins['plates'])} dividers print flat in front of the box and slide into the little rails "
                              "on the walls (where they cross, they slot together half way). The picture shows them in place.")
        else:
            made.notes.append("The dividers print with the box. They dip down at the walls so the lid's rim can close over them.")
    if s["scoop"]:
        made.notes.append("Each compartment has a curved scoop at the front, so small things slide out to your finger.")
    boxes.divider_handles(made, ins["lines"])
    made.notes.append(f"Prints open, in one go, with the hinge already joined ({g:.2f} mm gap). The lid prints upside down "
                      "behind the box: no supports. When it's cool, open and close it a few times to free the hinge. "
                      "A little rim under the lid holds it shut.")
    if not name.is_empty():
        made.notes.append("The name is printed into the lid's face that lies on the bed, so you won't see it in the picture "
                          "from above: it's on top when the box is shut.")
    return made


# ----------------------------------------------------------------------------
# Maze box
# ----------------------------------------------------------------------------
def make_maze(cols, rows, seed):
    """A maze on a cylinder (it wraps round left to right): every cell reachable, one path between any two cells.
    Returns the set of open passages, the cell where the way in comes down, and the goal cell on the bottom row."""
    rng = random.Random(seed)
    start = (rng.randrange(cols), 0)
    seen = {start}
    stack = [start]
    open_ = set()
    while stack:
        c, r = stack[-1]
        nbrs = [((c + dc) % cols, r + dr) for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= r + dr < rows]
        nbrs = [n for n in nbrs if n not in seen]
        if not nbrs:
            stack.pop()
            continue
        n = rng.choice(nbrs)
        open_.add(frozenset(((c, r), n)))
        seen.add(n)
        stack.append(n)
    # the goal: the bottom-row cell furthest along the maze from the way in
    dist = {start: 0}
    todo = [start]
    while todo:
        cur = todo.pop(0)
        c, r = cur
        for n in [((c + 1) % cols, r), ((c - 1) % cols, r), (c, r + 1), (c, r - 1)]:
            if n not in dist and frozenset((cur, n)) in open_:
                dist[n] = dist[cur] + 1
                todo.append(n)
    goal = max((cell for cell in dist if cell[1] == rows - 1), key=lambda cell: dist[cell])
    return open_, start, goal, dist


def maze_geometry(s):
    g = fit_gap(0.25)
    din = s["inside_d"]
    dg, dn = 1.6, 3.0                                    # groove depth, peg width
    wg = dn + 2 * 0.4                                    # groove width: room for the peg
    R = din / 2 + dg + 1.6
    cols = max(6, int(2 * math.pi * R / 6.5))
    p = 2 * math.pi * R / cols
    rows = int(s["rows"])
    pz = 7.0                                             # (room between rows for each groove's sloped roof)
    fl_h = 4.0
    rim = fl_h + 0.3
    z_home = rim + wg / 2 + 1.2
    zb = z_home + pz                                     # the bottom row of the maze
    zrow = lambda j: zb + (rows - 1 - j) * pz           # noqa: E731  row 0 is at the top
    top = zrow(0) + pz * 0.8
    open_, start, goal, dist = make_maze(cols, rows, int(s["seed"]))
    return dict(g=g, din=din, dg=dg, dn=dn, wg=wg, R=R, cols=cols, p=p, rows=rows, pz=pz, fl_h=fl_h, rim=rim,
                z_home=z_home, zrow=zrow, top=top, open=open_, start=start, goal=goal, dist=dist,
                Rs=R + g + 2.4)


def _groove_flat(pieces, dg):
    """The grooves, flat (x = distance round, y = height, z = out from the groove's floor), each with a roof that slopes
    up at 45 degrees towards the outside: a flat roof would hang over the groove and droop while it prints, and the
    cap's peg would catch on it."""
    out = []
    for cs in pieces:
        low = cs.extrude(0.01)
        top = cs.extrude(0.01).translate((0, 0, dg + 1.0 - 0.01))
        raised = cs.translate((0, dg + 1.0)).extrude(0.01).translate((0, 0, dg + 1.0 - 0.01))
        out.append(M.batch_hull([low, top, raised]))           # (the groove itself, widened upwards by its depth)
    return M.batch_boolean(out, ADD)


def _groove_solid(cs, R, dg):
    """Flat grooves (x = distance round, y = height; a flat shape, or a solid from _groove_flat) wrapped onto the outside
    of a cylinder of radius R, dg deep."""
    sol = (cs.extrude(dg + 1.0) if isinstance(cs, CS) else cs).refine_to_length(1.2)

    def wrap(v):
        v = np.asarray(v)
        a = v[:, 0] / R
        rr = R - dg + v[:, 2]
        return np.column_stack([rr * np.cos(a), rr * np.sin(a), v[:, 1]])
    return sol.warp_batch(wrap)


def maze_core(G):
    p, wg, zrow = G["p"], G["wg"], G["zrow"]
    cols = G["cols"]
    dot = makers.circle(wg)

    def seg(a, b):
        return (dot.translate(a) + dot.translate(b)).hull()
    pieces = []
    for pair in G["open"]:
        (c1, r1), (c2, r2) = sorted(pair)
        if r1 == r2:
            a = c1 if (c1 + 1) % cols == c2 else c2          # the cell on the left of the passage
            pieces.append(seg((a * p, zrow(r1)), ((a + 1) * p, zrow(r1))))
        else:
            pieces.append(seg((c1 * p, zrow(r1)), (c1 * p, zrow(r2))))
    sc, gc = G["start"][0], G["goal"][0]
    pieces.append(seg((sc * p, zrow(0)), (sc * p, G["top"] + wg)))          # the way in, from the top edge
    pieces.append(seg((gc * p, zrow(G["rows"] - 1)), (gc * p, G["z_home"])))  # the home notch under the goal
    flat = _groove_flat(pieces, G["dg"])
    span = cols * p
    # wrapped in two halves that overlap a little (one piece going all the way round would meet itself)
    halves = [flat ^ M.cube((span / 2 + p + 1.0, 400, 50)).translate((-p, -10, -10)),
              flat ^ M.cube((span / 2 + p + 1.0, 400, 50)).translate((span / 2 - 1.0, -10, -10))]
    grooves = M.batch_boolean([_groove_solid(h, G["R"], G["dg"]) for h in halves if not h.is_empty()], ADD)
    R, fl_h, top = G["R"], G["fl_h"], G["top"]
    core = M.cylinder(fl_h, G["Rs"], G["Rs"], 128) + M.cylinder(top, R, R, 128)
    core = core - M.cylinder(top, G["din"] / 2, G["din"] / 2, 128).translate((0, 0, 2.0))
    return core - grooves


def peg_at(G, col, z):
    """The peg inside the cap, sitting at a maze column and height."""
    R, dg, dn, g = G["R"], G["dg"], G["dn"], G["g"]
    length = (R + g + 0.8) - (R - dg + 0.4)
    peg = along_x(M.cylinder(length, dn / 2, dn / 2, 24)).translate((R - dg + 0.4, 0, z))
    return peg.rotate((0, 0, math.degrees(col * G["p"] / R)))


def maze_cap(G, s, peg_col):
    """The cap, as it sits when the box is shut (peg in the home notch)."""
    R, g, Rs, top, rim = G["R"], G["g"], G["Rs"], G["top"], G["rim"]
    ceiling = top + 0.8
    cap_t = 2.4
    cap = M.cylinder(ceiling + cap_t - rim, Rs, Rs, 128).translate((0, 0, rim)) - \
        M.cylinder(ceiling - rim + 1, R + g, R + g, 128).translate((0, 0, rim - 1))
    cap = cap + peg_at(G, peg_col, G["z_home"])
    name = M()
    if s["text"].strip():
        from .gifts import fit_inside, line_count
        cs = makers.stacked(s["text"], s["font"], 20.0, 2.4)
        cs = fit_inside(cs, makers.circle(2 * Rs), (0, 0, 2 * Rs * 0.8, 2 * Rs * 0.6), 2.5, s["letter_mm"], line_count(s["text"]))
        name = extrude(cs, 0.6, ceiling + cap_t - 0.6)
        cap = cap - name
    return cap, name, ceiling + cap_t


def maze_box(s, output):
    made = Made()
    G = maze_geometry(s)
    core = maze_core(G)
    cap, name, cap_top = maze_cap(G, s, G["goal"][0])
    # print the cap upside down beside the core
    shift = 2 * G["Rs"] + 8
    turn = lambda sol: sol.rotate((180, 0, 0)).translate((shift, 0, cap_top))          # noqa: E731
    made.add(s["core_slot"], core, "inside part")
    made.add(s["cap_slot"], turn(cap), "cap")
    if not name.is_empty():
        made.add(s["text_slot"], turn(name), "name")
    steps = G["dist"][G["goal"]]
    made.notes.append(f"Room inside: {G['din']:g} mm across and {G['top'] - 2:.0f} mm deep. The maze is {G['cols']} columns "
                      f"round and {G['rows']} rows down; the way through takes {steps} turns. Print the inside part standing "
                      "up and the cap upside down. To close it, drop the cap on, find the way in at the top, and steer down "
                      "the maze until the cap sits on the base.")
    return made


# ----------------------------------------------------------------------------
# Mould maker
# ----------------------------------------------------------------------------
def mould_shapes(s):
    """The shapes to cast, side by side, as one flat drawing."""
    from . import gifts
    kind = s["from"]
    if kind == "name":
        cs = makers.bolder(makers.stacked(s["text"], s["font"], s["size"], s["size"] * 0.18), s["weight"])
        return cs
    if kind in gifts.SHAPES:
        one = gifts.shape_of(kind, s["size"])
    else:
        one = makers.picture(kind, s["size"])
    if isinstance(one, tuple):
        one = one[0]
    one = makers.centred(one)
    n = int(s["copies"])
    cols = max(1, math.ceil(math.sqrt(n)))
    w, h = makers.size_of(one)
    gap = s["between"]
    out = []
    for i in range(n):
        out.append(one.translate(((i % cols) * (w + gap), -(i // cols) * (h + gap))))
    return union(*out)


MOULD_FROM = {"name": "A name or word", "heart": "Heart", "star": "Star", "circle": "Circle", "tree": "Christmas tree",
              "gingerbread": "Gingerbread person", "snowflake": "Snowflake", "bell": "Bell", "stocking": "Stocking",
              "paw": "Paw", "flower": "Flower", "crown": "Crown", "bow": "Bow"}


def mould(s, output):
    made = Made()
    shapes = mould_shapes(s)
    if shapes.is_empty():
        made.warnings.append("Type a word first.")
        return made
    shapes = makers.centred(shapes)
    d = s["depth"]
    m = s["margin"]
    w, h = makers.size_of(shapes)
    if s["kind"] == "direct":
        # the cavities are drawn back to front, so what comes out of the mould reads the right way round
        cav = shapes.mirror((1, 0))
        tray = makers.rounded_rect(w + 2 * m, h + 2 * m, 5)
        floor = 2.0
        sol = makers.round_top(extrude(tray, d + floor) - extrude(cav, d + 1, floor), tray, d + floor, 0.8)
        made.add(s["slot"], sol, "mould")
        casts = extrude(shapes, d).translate((0, -(h + 2 * m) - 10, 0))
        made.preview = [(s["slot"], sol, "mould"), (2, casts, "what comes out (not printed)")]
        made.notes.append(f"Pour straight into the cavities ({d:g} mm deep). Wipe a little release (oil, or soap for resin) "
                          "inside first. The writing reads backwards in the mould so the casts read the right way.")
        made.notes.append("3D prints have tiny gaps that hold germs, so for chocolate or ice use the silicone way instead, "
                          "with food-grade silicone.")
        made.notes.append("The 3D view shows what comes out in front of the mould; only the mould is printed.")
    else:
        base_t, wall, cover = 2.0, 1.6, 4.0
        inside = makers.rounded_rect(w + 2 * m, h + 2 * m, 5)
        walls = inside.offset(wall, ROUND) - inside
        sol = extrude(inside.offset(wall, ROUND), base_t) + extrude(walls, d + cover, base_t) + extrude(shapes, d, base_t)
        made.add(s["slot"], sol, "silicone master")
        vol = (inside.area() * (d + cover) - shapes.area() * d) / 1000
        made.notes.append(f"Pour silicone into the box until it's {cover:g} mm over the shapes: about {vol:.0f} ml. When it's set, "
                          "peel it out: the silicone is your mould. Silicone doesn't stick to PLA, but a coat of release spray helps.")
    return made


def _divider_fields():
    """The same divider settings as the Storage tray's (boxes.divider_fields; written out here because makers.py may
    load this file before boxes.py)."""
    return [F("cols", "Compartments across", "number", 1, min=1, max=12, step=1),
            F("dividers_x", "Where the dividers go, left to right (mm from the inside left, or evenly)", "text", "evenly"),
            F("rows", "Compartments front to back", "number", 1, min=1, max=12, step=1),
            F("dividers_y", "Where the dividers go, front to back (mm from the inside front, or evenly)", "text", "evenly")]


TEMPLATES = {
    "hinged_box": {
        "title": "Box with a hinged lid", "group": "Boxes and storage", "outputs": ["3d"], "build": hinged_box,
        "about": "A box and lid that print already joined by a hinge, with a name on the lid. A little rim keeps it shut.",
        "fields": [MM("width", "Inside width", 60, 30, 200), MM("depth", "Inside depth", 40, 20, 200), MM("height", "Inside height", 24, 12, 120),
                   *_divider_fields(),
                   CHOICE("div_kind", "Dividers", "printed", DIVIDER_KINDS),
                   CHECK("scoop", "A finger scoop at the front of each compartment", False),
                   MM("wall", "Wall thickness", 2, 1.2, 4, step=0.2), MM("corner", "Corner rounding", 4, 0, 20),
                   MM("divider", "Divider thickness", 1.6, 1.2, 4, step=0.1),
                   TEXT("", label="Name on the lid (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letter height", 14, 6, 40),
                   SLOT("box_slot", "Box colour", 1), SLOT("lid_slot", "Lid colour", 2), SLOT("text_slot", "Name colour", 3),
                   makers.when(SLOT("div_slot", "Divider colour", 4), div_kind=["slot"])]},
    "maze_box": {
        "title": "Maze gift box", "group": "Games and puzzles", "outputs": ["3d"], "build": maze_box,
        "about": "A gift box that only opens by steering a hidden peg through a maze. Put money or a gift card inside.",
        "fields": [MM("inside_d", "Room inside (across)", 40, 20, 90), F("rows", "Maze rows (more = harder and taller)", "number", 7, min=3, max=16, step=1),
                   F("seed", "Maze number (a different maze for each)", "number", 1, min=1, max=9999, step=1),
                   TEXT("", label="Name on the cap (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letter height", 12, 6, 30),
                   SLOT("core_slot", "Inside part colour", 1), SLOT("cap_slot", "Cap colour", 2), SLOT("text_slot", "Name colour", 3)]},
    "mould": {
        "title": "Mould maker", "group": "Workshop", "outputs": ["3d"], "build": mould,
        "about": "A mould for soap, resin, wax or plaster: pour straight in, or print a master and pour silicone round it.",
        "fields": [CHOICE("kind", "Kind of mould", "direct", {"direct": "Pour straight in", "silicone": "Silicone mould (print a master)"}),
                   CHOICE("from", "Shape", "heart", MOULD_FROM), TEXT("Love", label="Word (for a name or word)"), FONT("Fredoka Bold"),
                   MM("weight", "Fatten the letters", 1.0, 0, 3, step=0.1),
                   MM("size", "Size", 40, 10, 150), F("copies", "How many (shapes)", "number", 4, min=1, max=24, step=1),
                   MM("between", "Space between", 6, 3, 20), MM("depth", "Depth", 12, 3, 40), MM("margin", "Edge round them", 8, 4, 25),
                   SLOT("slot", "Colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
