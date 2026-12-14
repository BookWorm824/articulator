"""Fitted gift box (Build list 6): a present box for a set of small made things. You say what goes inside and how big
one of them is; the box gets a tray of pockets in tidy rows that fit them, and a lift-off lid with a raised label.

  pockets   one for each thing: round, square or long, each bigger than the thing by your printer's push fit plus a
            little easy-lift room (never scaled with the box). Square corners are only just eased, so a sharp-cornered
            thing still drops in. The pockets are about half as deep as the things are tall, so they stand proud.
  scoops    a round finger scoop at the front of every pocket (long things lying side by side share one trough across
            their middles), down to just above the pocket floor, with a rounded bottom: it prints with no supports.
  box       soft rounded corners, a chamfered bottom, walls up to just over the things' height, and a thin collar round
            the rim. A thumb dent in each short side to lift the lid.
  lid       a soft-edged slab with a groove underneath that drops over the collar, so it can't slide off. On top, in a
            second colour: your words and a small shape (heart, star, bow) inside a thin raised frame. In a third colour,
            if you like: a ribbon band over the lid with a flat bow on it.

Both parts print flat as they come (the lid the right way up, label on top) with no supports.
The design brief: research/gift-box-art-direction.md.
"""
from __future__ import annotations

import math

import manifold3d

from . import makers
from .makers import CHECK, CHOICE, MM, F, Made, extrude, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
GROUP = "Boxes and storage"
SLOTS = {"box": 1, "label": 2, "ribbon": 3, "things": 8}
# the colours it is shown in until it has a colour set of its own (filament 1 first): mint, navy, coral ... butter
OWN_COLOURS = ["#a8cfb2", "#263f5a", "#f25f5c", "#d8c29d", "#78b7d0", "#b7a4d6", "#2f6f73", "#f2d36b"]
OWN_NAMES = {1: "soft mint", 2: "navy", 3: "coral"}

INSIDE = {"round": "Round things", "square": "Square things", "long": "Long things (crayons, tools)",
          "mixed": "Mixed pockets (some of each)"}
SHAPES = {"heart": "Heart", "star": "Star", "bow": "Bow", "none": "None"}
FONT = "Fredoka Bold"

# sizes (mm), never scaled
EASY = 0.35               # easy-lift room round each thing, on top of your push fit
WALL = 2.0                # the least wall between two pockets
EDGE_IN = 2.0             # between the outermost pockets and the box's wall
SIDE = 4.0                # the box's wall
FLOOR = 2.0               # under the pockets
CLEAR = 1.0               # room between the things and the lid
R_IN = 6.0                # the inside corners' radius (the outside's is this plus the wall)
COLLAR_T, COLLAR_H = 1.6, 2.0     # the collar on the rim that the lid's groove drops over
LID_T = 4.4               # the lid
GROOVE_D = 2.4            # how deep the groove under the lid is (a little more than the collar is tall)
LID_SOFT = 2.0            # how far the lid's top edge is rounded over
CHAMFER = 0.8             # round the box's bottom edge
REVEAL = 0.5              # the small chamfers where lid and box meet (they read as one neat line)
SCOOP_R = 8.0             # the biggest finger scoop (16 mm across)
TROUGH_R = 9.0            # the trough across a row of long things
WORDS_UP, FRAME_UP = 1.2, 0.8     # how far the label stands up from the lid
SINK = 0.4                # and how far each colour is set into it (so the colours print as one piece)
RIBBON = 0.8              # how far the ribbon stands out from the lid
BOW_UP = 0.9              # and the bow from the ribbon


# ----------------------------------------------------------------------------
# What goes inside: the pockets, in tidy rows
# ----------------------------------------------------------------------------
def _pocket(kind, w, d, room, lying=False):
    """One pocket for a thing `w` across and `d` front to back: {"item", "pocket"} flat shapes about (0, 0)."""
    if kind == "round":
        item, hole = CS.circle(w / 2, 96), CS.circle(w / 2 + room, 96)
    else:
        item = CS.square((w, d), True)
        hole = makers.rounded_rect(w + 2 * room, d + 2 * room, min(1.0, 2.0 * room))
    return {"kind": kind, "item": item, "pocket": hole, "w": w + 2 * room, "d": d + 2 * room, "lying": lying}


def things(s, room):
    """The pockets asked for, as rows from the back of the box to the front: [{"pockets": [...], "trough": bool}],
    and how tall the tallest thing is."""
    kind = s["inside"] if s["inside"] in INSIDE else "round"
    n = max(1, int(round(float(s["count"]))))
    dia, sw, sd = float(s["dia"]), float(s["sq_w"]), float(s["sq_d"])
    ll, lw = float(s["long_l"]), float(s["long_w"])
    h, lh = float(s["height"]), float(s["long_h"])
    if kind == "round":
        return _rows([_pocket("round", dia, dia, room) for _ in range(n)]), h, {"round": n}
    if kind == "square":
        return _rows([_pocket("square", sw, sd, room) for _ in range(n)]), h, {"square": n}
    if kind == "long":                                        # side by side, sharing a trough across their middles
        return _rows([_pocket("long", lw, ll, room) for _ in range(n)], trough=True), lh, {"long": n}
    # some of each: one long pocket across the front (from two pockets up), the rest round ones then square ones
    n_long = 1 if n >= 2 else 0
    n_round = math.ceil((n - n_long) / 2)
    n_square = n - n_long - n_round
    longs = [_pocket("long", ll, lw, room, lying=True) for _ in range(n_long)]
    rounds = [_pocket("round", dia, dia, room) for _ in range(n_round)]
    squares = [_pocket("square", sw, sd, room) for _ in range(n_square)]
    widest = max([p["w"] for p in longs] + [3 * max(rounds[0]["w"], squares[0]["w"] if squares else 0) + 2 * WALL])
    rows = []
    for group in (rounds, squares, longs):
        if not group:
            continue
        per = max(1, int((widest + WALL) // (group[0]["w"] + WALL)))
        per = math.ceil(len(group) / math.ceil(len(group) / per))          # (even rows: 4 as 2 + 2, not 3 + 1)
        rows += [{"pockets": group[k:k + per], "trough": False} for k in range(0, len(group), per)]
    tallest = max([h] * bool(rounds or squares) + [lh] * bool(longs))
    return rows, tallest, {"round": n_round, "square": n_square, "long": n_long}


def _scoop_r(p):
    return min(SCOOP_R, max(4.0, 0.3 * p["w"]))


def _trough_r(p):
    return min(TROUGH_R, max(4.0, 0.3 * p["d"]))


def _row_size(pockets, trough):
    """(width, how far it reaches behind its middle line, how far in front) of one row."""
    w = sum(p["w"] for p in pockets) + WALL * (len(pockets) - 1)
    back = max(p["d"] for p in pockets) / 2
    if trough:
        r = _trough_r(pockets[0])
        return w + 2 * max(0.6 * r, r - pockets[0]["w"] / 2), back, back
    return w, back, max(p["d"] / 2 + 0.6 * _scoop_r(p) for p in pockets)


def _rows(pockets, trough=False):
    """Pockets all alike set in the tidiest rows: a shape a little wider than deep, full rows when it can."""
    n = len(pockets)
    best = None
    for r in range(1, n + 1):
        cols = math.ceil(n / r)
        if math.ceil(n / cols) != r:
            continue
        w, back, front = _row_size(pockets[:cols], trough)
        d = r * (back + front) + (r - 1) * WALL
        long_, short = max(w, d), min(w, d)
        score = abs(math.log(long_ / short / 1.3)) + (0.3 + 0.35 * (cols * r - n) if n % cols else 0.0)
        if best is None or score < best[0] - 1e-9:
            best = (score, cols)
    cols = best[1]
    return [{"pockets": pockets[k:k + cols], "trough": trough} for k in range(0, n, cols)]


def _scoop(cx, cy, r, top, bottom, dx=0.0):
    """A finger scoop: straight sides down from the top, then a rounded bowl (it faces up, so no supports). With `dx` it
    is a trough that long across. Returns (what to cut away, its outline seen from above)."""
    bowl = min(r, (top - bottom) * 0.8)
    solids, rings = [], []
    for x in ([cx - dx, cx + dx] if dx > 0.01 else [cx]):
        solids.append(M.sphere(1.0, 48).scale((r, r, bowl)).translate((x, cy, bottom + bowl)))
        solids.append(M.cylinder(1.0, r, r, 48).translate((x, cy, top + 0.5)))
        rings.append(CS.circle(r, 48).translate((x, cy)))
    return M.batch_hull(solids), CS.batch_hull(rings)


def layout(rows, depth):
    """Where everything goes, with the middle of the tray at (0, 0): the pockets (each {"kind", "item", "pocket"} in
    place), the scoops [(cut, outline)], and the tray's size. The box is always wider than it is deep (a row of long
    things that comes out deeper than wide is turned a quarter round), so the label on the lid has room."""
    top, bottom = FLOOR + depth, FLOOR + 0.8
    placed, scoops = [], []
    y = 0.0
    x_most = 0.0
    for row in rows:
        w, back, front = _row_size(row["pockets"], row["trough"])
        inner = sum(p["w"] for p in row["pockets"]) + WALL * (len(row["pockets"]) - 1)
        x = -inner / 2
        yc = y - back
        for p in row["pockets"]:
            cx = x + p["w"] / 2
            placed.append({"kind": p["kind"], "lying": p["lying"], "item": p["item"].translate((cx, yc)),
                           "pocket": p["pocket"].translate((cx, yc)), "at": (cx, yc)})
            if not row["trough"]:
                r = _scoop_r(p)
                scoops.append(_scoop(cx, yc - p["d"] / 2 + 0.4 * r, r, top, bottom))
            x += p["w"] + WALL
        if row["trough"]:
            r = _trough_r(row["pockets"][0])
            reach = max(0.0, inner / 2 - 0.4 * r)
            scoops.append(_scoop(0.0, yc, r, top, bottom, reach))
        x_most = max(x_most, w)
        y -= back + front + WALL
    W, D = x_most, -y - WALL
    mid = (0.0, -D / 2)
    turn = 90.0 if D > W * 1.02 else 0.0

    def put2(cs):
        return cs.translate((-mid[0], -mid[1])).rotate(turn)

    def put3(sol):
        return sol.translate((-mid[0], -mid[1], 0.0)).rotate((0.0, 0.0, turn))

    out = []
    for p in placed:
        cs = put2(p["item"])
        b = cs.bounds()
        out.append({"kind": p["kind"], "item": cs, "pocket": put2(p["pocket"]), "at": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)})
    return out, [(put3(c), put2(o)) for c, o in scoops], ((D, W) if turn else (W, D))


# ----------------------------------------------------------------------------
# The box and its lid
# ----------------------------------------------------------------------------
def _block(cs, h, bottom=0.0, top=0.0, z=0.0):
    """A rounded shape `h` tall with 45 degree chamfers round its bottom and top edges (for shapes with no dents)."""
    parts = [extrude(cs, h - bottom - top, z + bottom)]
    if bottom > 0:
        parts.append(extrude(cs.offset(-bottom, ROUND), 0.01, z))
    if top > 0:
        parts.append(extrude(cs.offset(-top, ROUND), 0.01, z + h - 0.01))
    return M.batch_hull(parts)


def plans(W, D):
    """The box's flat shapes for a tray W x D: (outside, inside)."""
    cavity = makers.rounded_rect(W + 2 * EDGE_IN, D + 2 * EDGE_IN, R_IN)
    return cavity.offset(SIDE, ROUND, circular_segments=96), cavity


def box(placed, scoops, size, depth, tallest):
    """The box with its tray of pockets, standing on the bed. Returns (solid, the height its lid sits at)."""
    outer, cavity = plans(*size)
    top, rim = FLOOR + depth, FLOOR + tallest + CLEAR
    holes = makers.union(*[p["pocket"] for p in placed], *[o for _, o in scoops])
    # the tray (a little wider than the inside, so it joins the wall), its pockets' mouths eased
    tray_cs = cavity.offset(1.0, ROUND)
    tray = extrude(tray_cs, top) - extrude(makers.union(*[p["pocket"] for p in placed]), depth + 1.0, FLOOR)
    for cut, _ in scoops:
        tray = tray - cut
    tray = makers.round_top(tray, tray_cs - holes, top, 0.6)
    shell = _block(outer, rim, CHAMFER, REVEAL) - extrude(cavity, rim + 2, -1.0)       # (the wall; the tray fills it)
    collar = _block(cavity.offset(COLLAR_T, ROUND), COLLAR_H + 0.01, 0.0, 0.4, rim - 0.01) - extrude(cavity, COLLAR_H + 2, rim - 1)
    body = shell + tray + collar
    b = outer.bounds()
    for x in (b[0], b[2]):                                    # a thumb dent in each short side, to lift the lid
        body = body - M.sphere(1.0, 48).scale((2.0, 9.0, 3.0)).translate((x, 0.0, rim))
    return body, rim


def lid(size, gap, words="", shape="none", ribbon=False):
    """The lid lying as it prints, on the bed with its label up: [(slot, solid)] with the lid itself first, and what the
    label came out as ({"cap": how tall the capitals are, or None})."""
    outer, cavity = plans(*size)
    whole = makers.soft_extrude(outer, LID_T, 0.0, LID_SOFT) ^ M.batch_hull(
        [extrude(outer.offset(-REVEAL, ROUND), 0.01), extrude(outer, LID_T + 1, REVEAL)])
    groove = cavity.offset(COLLAR_T + gap, ROUND) - cavity.offset(-gap, ROUND)
    base = whole - extrude(groove, GROOVE_D + 0.01, -0.01)
    b = outer.bounds()
    Wo, Do = b[2] - b[0], b[3] - b[1]
    inset = LID_SOFT + 1.2                                    # the flat part of the top
    x0, x1, y0, y1 = b[0] + inset, b[2] - inset, b[1] + inset, b[3] - inset
    flat = outer.offset(-inset, ROUND)
    parts, info = [], {"cap": None}

    if ribbon:
        rw = min(18.0, max(10.0, 0.13 * Wo))
        bx = b[0] + max(0.22 * Wo, inset + 3.0 + rw / 2)
        strip = CS.square((rw, Do + 10), True).translate((bx, 0.0))
        band = (makers.soft_extrude(outer.offset(RIBBON, ROUND, circular_segments=96), LID_T + RIBBON, 0.0, LID_SOFT + RIBBON)
                ^ extrude(strip, LID_T + 5)) - whole
        bow, knot = _bow()
        bw, bh = makers.size_of(bow)
        k = min(2.0 * (bx - x0) / bw, 2.6 * rw / bw, 0.5 * (y1 - y0) / bh)
        bow = bow.scale((k, k)).translate((bx, 0.0)) ^ flat
        knot = knot.scale((k, k)).translate((bx, 0.0))
        bow_solid = makers.soft_extrude(bow, SINK + RIBBON + BOW_UP, LID_T - SINK, 0.6) \
            + makers.soft_extrude(knot, RIBBON + BOW_UP + 0.7, LID_T, 0.6)
        parts += [(SLOTS["ribbon"], band - bow_solid), (SLOTS["ribbon"], bow_solid)]
        x0 = max(bx + rw / 2 + 4.0, bow.bounds()[2] + 3.0)

    label = _label(str(words).strip(), shape, x1 - x0, y1 - y0, info)
    if label is not None:
        frame, raised = label
        at = ((x0 + x1) / 2, (y0 + y1) / 2)
        up = makers.soft_extrude(raised.translate(at), SINK + WORDS_UP, LID_T - SINK, 0.5)
        parts.append((SLOTS["label"], up))
        if not frame.is_empty():
            parts.append((SLOTS["label"], makers.soft_extrude(frame.translate(at), SINK + FRAME_UP, LID_T - SINK, 0.35)))
    for _, sol in parts:
        if sol.bounding_box()[2] > 0.5:                       # (everything set into the top; the ribbon band wraps round it)
            base = base - sol
    return [(SLOTS["box"], base)] + parts, info


def _bow():
    """A flat ribbon bow of our own, about 1.3 wide: (two plump loops and two tails, the knot that stands a little higher)."""
    def soft(cs, r):
        return cs.offset(-r, ROUND).offset(r, ROUND, circular_segments=32)
    loop = soft(makers.poly([(0.0, 0.05), (0.46, 0.36), (0.64, 0.24), (0.64, -0.14), (0.46, -0.26), (0.0, -0.05)]), 0.1)
    tail = soft(makers.poly([(0.02, -0.02), (0.3, -0.6), (0.19, -0.55), (0.1, -0.66), (-0.08, -0.08)]), 0.03)
    knot = soft(CS.square((0.26, 0.3), True), 0.1)
    return makers.union(loop, loop.mirror((1, 0)), tail, tail.mirror((1, 0)), knot), knot


def _fit(cs, w, h, most=1.0):
    sw, sh = makers.size_of(cs)
    k = min(most, w / max(sw, 1e-6), h / max(sh, 1e-6))
    return cs.scale((k, k)), k


def _words(text, w, h, most_cap):
    """The words as big as they go in w x h (on one line, or two or three if that makes them bigger): (shape, capital height)."""
    from . import text2d
    tries = [text]
    bits = text.split()
    tries += [" ".join(bits[:k]) + "\n" + " ".join(bits[k:]) for k in range(1, len(bits))]
    tries += [" ".join(bits[:j]) + "\n" + " ".join(bits[j:k]) + "\n" + " ".join(bits[k:])
              for j in range(1, len(bits)) for k in range(j + 1, len(bits))][:40]
    best = None
    for t in tries:
        cs = text2d.text_shape(t, FONT, 10.0)
        if cs.is_empty():
            continue
        fitted, k = _fit(makers.centred(cs), w, h, most_cap / 10.0)
        if best is None or k > best[1] + 1e-6:
            best = (fitted, k)
    if best is None:
        return CS(), 0.0
    return makers.centred(makers.sturdy(best[0], 1.0)), best[1] * 10.0


def _label(text, shape, aw, ah, info):
    """The label for a space aw x ah, about (0, 0): (a thin frame, the words and the little shape), or None."""
    pad, line = 4.5, 1.2
    iw, ih = aw - 2 * (pad + line + 1.0), ah - 2 * (pad + line + 1.0)
    if iw < 12 or ih < 8 or (not text and shape == "none"):
        return None
    pic = makers.picture(shape, 10.0) if shape in SHAPES and shape != "none" else CS()
    if text and not pic.is_empty():
        ph = min(20.0, 0.4 * ih, 0.5 * iw)
        pic, _ = _fit(makers.centred(pic), iw, ph, 10.0)
        gap = max(2.5, 0.08 * ih)
        txt, cap = _words(text, iw, ih - makers.size_of(pic)[1] - gap, 15.0)
        if txt.is_empty():
            return None
        th, ph = makers.size_of(txt)[1], makers.size_of(pic)[1]
        total = th + gap + ph
        raised = pic.translate((0.0, total / 2 - ph / 2)) + txt.translate((0.0, -total / 2 + th / 2))
    elif text:
        raised, cap = _words(text, iw, ih, 16.0)
        if raised.is_empty():
            return None
    else:
        raised, _ = _fit(makers.centred(pic), iw, min(ih, 30.0), 10.0)
        cap = None
    info["cap"] = cap
    cw, ch = makers.size_of(raised)
    fw, fh = cw + 2 * (pad + line), ch + 2 * (pad + line)
    fw = max(fw, min(aw - 2.0, fh * 1.25))                    # (never a tall thin frame)
    rr = min(7.0, fh / 2 - 0.1)
    ring = makers.rounded_rect(fw, fh, rr)
    frame = ring - ring.offset(-line, ROUND)
    return frame, raised


def _thing(p, h, z):
    """One of your things standing in its pocket, for the picture."""
    return makers.soft_extrude(p["item"].offset(-0.3, ROUND), h, z + 0.05, min(1.5, h * 0.2))


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def gift_box(s, output, folder=None, bed=None):
    from . import bedfit, calibrate, project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    room = fit + EASY                                         # your push fit plus easy-lift room: never scaled
    gap = fit + 0.1                                           # the lid lifts off easily but can't slide
    rows, tallest, counts = things(s, room)
    depth = min(tallest, max(4.0, min(14.0, 0.5 * tallest)))
    placed, scoops, size = layout(rows, depth)
    body, rim = box(placed, scoops, size, depth, tallest)
    shape = s["shape"] if s["shape"] in SHAPES else "none"
    try:
        lid_parts, info = lid(size, gap, s["text"], shape, bool(s["ribbon"]))
    except ValueError as e:                                   # (a letter the font doesn't have)
        made.warnings.append(f"{e} The lid is shown without the words.")
        lid_parts, info = lid(size, gap, "", shape, bool(s["ribbon"]))

    whole_lid = M.batch_boolean([sol for _, sol in lid_parts], manifold3d.OpType.Add)
    items = [{"id": "Box", "solids": [body], "qty": 1, "colored": [(SLOTS["box"], body)]},
             {"id": "Lid", "solids": [whole_lid], "qty": 1, "colored": lid_parts}]
    packed = project.pack(items, bed, tidy_turn=False)
    made.plates = []
    for k, pl in enumerate(packed):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    two_plates = len(made.plates) > 1
    if not two_plates:
        made.plates = None

    # the picture: the open box with your things in it, and the lid lying beside it with its label up
    outer, _ = plans(*size)
    ob = outer.bounds()
    Wo, Do = ob[2] - ob[0], ob[3] - ob[1]
    dx = Wo / 2 + 7.0
    shown = [(SLOTS["box"], body.translate((-dx, 0.0, 0.0)), "Box")]
    if s["show_things"]:
        h_of = {"round": float(s["height"]), "square": float(s["height"]), "long": float(s["long_h"])}
        for p in placed:
            shown.append((SLOTS["things"], _thing(p, h_of[p["kind"]], FLOOR).translate((-dx, 0.0, 0.0)), "your things (not printed)"))
    shown += [(slot, sol.translate((dx, -0.12 * Do, 0.0)), "Lid") for slot, sol in lid_parts]
    made.preview = shown
    made.view = 0.42
    if "palette" not in s:                                    # (until the tool has a colour set of its own to choose from)
        made.palette = list(OWN_COLOURS)

    H = rim + COLLAR_H
    lim = (bed[0] - bedfit.EDGE, bed[1] - bedfit.EDGE)
    lid_d = Do + (2 * RIBBON if s["ribbon"] else 0.0)
    if not bedfit.fits(Wo, lid_d, *lim):
        made.warnings.append(f"The box would be {Wo:.0f} x {lid_d:.0f} mm, bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. "
                             "Put fewer things in it, or make two smaller boxes.")
    tall = bed[2] if len(bed) > 2 else 256.0
    if H > tall - 2:
        made.warnings.append(f"The box would be {H:.0f} mm tall, taller than your printer can print ({tall:g} mm).")
    wanted = bool(str(s["text"]).strip()) or shape != "none"
    if wanted and not any(slot == SLOTS["label"] for slot, _ in lid_parts) and not made.warnings:
        made.warnings.append("The lid is too small for a label, so it is left plain. "
                             + ("Turn the ribbon off to make room, or put more things in the box." if s["ribbon"]
                                else "Put more things in the box to make it bigger."))
    if info["cap"] is not None and info["cap"] < 5.0:
        made.warnings.append(f"The words on the lid come out small ({info['cap']:.1f} mm tall letters) and may not print "
                             "clearly. Use fewer words, or turn the ribbon off to give them more room.")

    said = {"round": ("round pocket", f"{float(s['dia']):g} mm across"),
            "square": ("square pocket", f"{float(s['sq_w']):g} x {float(s['sq_d']):g} mm"),
            "long": ("long pocket", f"{float(s['long_l']):g} x {float(s['long_w']):g} mm")}
    what = ", ".join(f"{n} {said[k][0]}{'s' if n != 1 else ''} for things {said[k][1]}" for k, n in counts.items() if n)
    made.notes.append(f"A gift box {Wo:.0f} x {Do:.0f} mm and {H + LID_T - COLLAR_H:.0f} mm tall with its lid on: {what}. "
                      f"There is room for things up to {tallest:g} mm tall under the lid.")
    made.notes.append(f"Each pocket is {room:.2f} mm bigger all round than the thing that goes in it (your printer's "
                      f"{fit:g} mm push fit plus {EASY:g} mm so it lifts out easily), and {depth:g} mm deep. "
                      "A finger scoop at each pocket lets you lift things out. Measure one of your things with a ruler "
                      "at its widest; if it comes out snug, make the size 0.5 mm bigger.")
    made.notes.append("How to print, no supports: the box as it stands, open side up; the lid flat with its label on top. "
                      + ("They are on two plates (two prints). " if two_plates else "Both fit on one plate. ")
                      + f"The lid drops over a thin collar on the box's rim ({gap:.2f} mm of air each side), so it lifts "
                      "straight off but can't slide. Lift it by the thumb dent in each short side.")
    colours = [f"filament 1 for the box and lid ({OWN_NAMES[1]} in the picture)"]
    if any(slot == SLOTS["label"] for slot, _ in lid_parts):
        colours.append(f"filament 2 for the label ({OWN_NAMES[2]})")
    if s["ribbon"]:
        colours.append(f"filament 3 for the ribbon and bow ({OWN_NAMES[3]})")
    made.notes.append("Colours: " + ", ".join(colours) + ". Only the lid has more than one colour; the box itself is a "
                      "plain one-colour print. Soft, matte colours suit a present best.")
    return made


def _join():
    makers.TEMPLATES["gift_box"] = {
        "title": "Fitted gift box", "group": GROUP, "outputs": ["3d"], "build": gift_box, "needs_folder": True,
        "about": "A present box for a set of small made things. Say what goes inside, how many and how big one is: you get "
                 "a tray of pockets in tidy rows that fit them, with finger scoops to lift them out, in a soft rounded box "
                 "with a lift-off lid. The lid has your words and a little shape raised in a second colour, and a ribbon "
                 "if you like. Prints flat with no supports.",
        "fields": [CHOICE("inside", "What goes inside", "round", INSIDE),
                   F("count", "How many", "number", 6, min=1, max=24, step=1),
                   when(MM("dia", "Round things: how far across one is", 30, 8, 120), inside=["round", "mixed"]),
                   when(MM("sq_w", "Square things: width of one", 30, 8, 120), inside=["square", "mixed"]),
                   when(MM("sq_d", "Square things: depth of one (front to back)", 30, 8, 120), inside=["square", "mixed"]),
                   when(MM("height", "Height of one (how tall it stands in the box)", 20, 4, 120), inside=["round", "square", "mixed"]),
                   when(MM("long_l", "Long things: length of one", 92, 20, 220), inside=["long", "mixed"]),
                   when(MM("long_w", "Long things: width of one", 9, 4, 60), inside=["long", "mixed"]),
                   when(MM("long_h", "Long things: how thick one is, lying down", 9, 4, 60), inside=["long", "mixed"]),
                   F("text", "Words on the lid (a name, or who it is for)", "text", "For you"),
                   CHOICE("shape", "Little shape on the lid", "heart", SHAPES),
                   CHECK("ribbon", "A ribbon and bow across the lid (a third colour)", True),
                   CHECK("show_things", "Show your things in their pockets (not printed)", True)]}


_join()
