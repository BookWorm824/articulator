"""Batch 13 (the plan: articulator-plan-makers.md): things made of flat pieces that slot together.

- Slot-together model: any model (a sample dinosaur, one of your projects, or a file you add) sliced into flat
  laser-cut pieces, a row of cross pieces and a few side pieces, with half-depth slots where they cross, so they
  push together into a 3D puzzle you can stand on a shelf. Every piece is labelled.
- Drawer dividers: slot-together divider strips that fill a drawer edge to edge (laser), or the same grid as one
  printed insert.

Slots use your material thickness less the kerf, so pieces push together snugly.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CS, MM, SLOT, F, Made, extrude, union, when, CHOICE

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
MITER = manifold3d.JoinType.Miter


def strip_x(lo, hi, y0=-1e4, y1=1e4):
    """Everything between x = lo and x = hi in a flat shape's own coordinates."""
    return CS.square((hi - lo, y1 - y0)).translate((lo, y0))


def above(z, keep_above=True):
    return CS.square((2e4, 1e4)).translate((-1e4, z if keep_above else z - 1e4))


def intervals(cs):
    """The heights (lo, hi) of each separate bit of a flat shape."""
    out = []
    for p in cs.decompose():
        if p.area() > 0.05:
            b = p.bounds()
            out.append((b[1], b[3], p))
    return out


def section_x(solid, a):
    """The model's cross-section on the plane x = a, as a flat shape in (y, z)."""
    return solid.transform(np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], float)).slice(a)


def section_y(solid, b):
    """The model's cross-section on the plane y = b, as a flat shape in (x, z)."""
    return solid.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]], float)).slice(-b)


def placed_x(cs, a, t):
    """A cross piece back in the model, t thick, centred on x = a."""
    return extrude(cs, t, -t / 2).transform(np.array([[0, 0, 1, a], [1, 0, 0, 0], [0, 1, 0, 0]], float))


def placed_y(cs, b, t):
    """A side piece back in the model, t thick, centred on y = b."""
    return extrude(cs, t, -t / 2).transform(np.array([[1, 0, 0, 0], [0, 0, -1, b], [0, 1, 0, 0]], float))


def sliced(s, solid):
    """The pieces, slotted. Returns a list of dicts: {"name", "cs", "kind" ("A" across / "B" side), "at", "joints"}."""
    t, kerf = s["material"], s["kerf"]
    w = t - kerf
    b = solid.bounding_box()
    nx, ny = int(s["across"]), int(s["sides"])
    xs = [b[0] + (i + 0.5) * (b[3] - b[0]) / nx for i in range(nx)]
    spread = (b[4] - b[1]) * s["side_spread"] / 100.0
    ys = [0.0] if ny == 1 else [-spread / 2 + spread * j / (ny - 1) for j in range(ny)]
    tidy = max(0.4, t * 0.2)
    A = []
    for a in xs:
        for p in section_x(solid, a).offset(-tidy, ROUND).offset(tidy, ROUND).decompose():
            if p.area() > 6 * t * t:
                A.append({"kind": "A", "at": a, "cs": p, "joints": 0})
    B = []
    for y in ys:
        for p in section_y(solid, y).offset(-tidy, ROUND).offset(tidy, ROUND).decompose():
            if p.area() > 6 * t * t:
                B.append({"kind": "B", "at": y, "cs": p, "joints": 0})
    for pa in A:
        for pb in B:
            a, y = pa["at"], pb["at"]
            ba, bb = pa["cs"].bounds(), pb["cs"].bounds()
            if not (ba[0] + w / 2 < y < ba[2] - w / 2 and bb[0] + w / 2 < a < bb[2] - w / 2):
                continue
            ia = intervals(pa["cs"] ^ strip_x(y - t / 2, y + t / 2))
            ib = intervals(pb["cs"] ^ strip_x(a - t / 2, a + t / 2))
            for lo1, hi1, _ in ia:
                for lo2, hi2, _ in ib:
                    lo, hi = max(lo1, lo2), min(hi1, hi2)
                    if hi - lo < 2 * t + 2:
                        continue
                    zm = (lo + hi) / 2
                    # the cross piece is slotted from the top down to the middle, the side piece from the bottom up
                    for comp in (pa["cs"] ^ strip_x(y - w / 2, y + w / 2)).decompose():
                        cb = comp.bounds()
                        if cb[1] <= zm <= cb[3] and cb[3] >= hi - 1e-6:
                            pa["cs"] = pa["cs"] - (comp ^ above(zm, True))
                    for comp in (pb["cs"] ^ strip_x(a - w / 2, a + w / 2)).decompose():
                        cb = comp.bounds()
                        if cb[1] <= zm <= cb[3] and cb[1] <= lo + 1e-6:
                            pb["cs"] = pb["cs"] - (comp ^ above(zm, False))
                    pa["joints"] += 1
                    pb["joints"] += 1
    pieces = []
    for kind, group in (("A", A), ("B", B)):
        k = 0
        for p in sorted(group, key=lambda q: (q["at"], q["cs"].bounds()[1])):
            if p["joints"] == 0:
                continue
            for bit in p["cs"].decompose():            # a slot can't split a piece, but be sure every bit is its own piece
                if bit.area() > 6 * t * t:
                    k += 1
                    pieces.append({**p, "cs": bit, "name": f"{kind}{k}"})
    dropped = sum(1 for p in A + B if p["joints"] == 0)
    return pieces, dropped


def label_for(piece, height=5.0):
    """The piece's name, engraved somewhere roomy inside it (or nothing if it's too thin)."""
    from . import text2d
    txt = makers.centred(text2d.text_shape(piece["name"], "Fredoka Bold", height))
    tw, th = makers.size_of(txt)
    room = piece["cs"].offset(-(max(tw, th) / 2 + 2.0), ROUND)
    if room.is_empty():
        return CS()
    big = max(room.decompose(), key=lambda q: q.area())
    b = big.bounds()
    spot = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    if (big ^ CS.circle(0.1, 8).translate(spot)).is_empty():
        pts = big.to_polygons()[0]
        spot = tuple(pts[len(pts) // 2])
    return txt.translate(spot)


def slot_model(s, output, folder=None, bed=None):
    from . import models
    from .laser_tools import nest_pieces
    made = Made()
    try:
        solid = models.load(s["model"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    b = solid.bounding_box()
    if b[4] - b[1] > b[3] - b[0]:
        solid = solid.rotate((0, 0, 90))
    b = solid.bounding_box()
    k = s["size"] / max(b[3] - b[0], b[4] - b[1], b[5] - b[2])
    solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    t = s["material"]
    pieces, dropped = sliced(s, solid)
    if not pieces:
        made.warnings.append("The pieces don't cross anywhere. Try more side pieces, or spread them wider.")
        return made
    made.preview = [(s["slot"] if p["kind"] == "A" else s["side_slot"],
                     placed_x(p["cs"], p["at"], t) if p["kind"] == "A" else placed_y(p["cs"], p["at"], t), p["name"]) for p in pieces]
    gap = 3.0
    shapes = [p["cs"] for p in pieces]
    placed, too_big, n_sheets = nest_pieces(shapes, s["sheet_w"], s["sheet_h"], gap, [0, 90, 180, 270])
    step = s["sheet_w"] + 20.0
    for sheet_k, i, deg, (x, y) in placed:
        p = pieces[i]
        grown = p["cs"].offset(gap / 2 + 0.25, ROUND)
        turned = grown.rotate(deg) if deg else grown
        bb = turned.bounds()

        def put(cs, deg=deg, bb=bb, x=x, y=y, ox=sheet_k * step):
            return (cs.rotate(deg) if deg else cs).translate((-bb[0] + x + ox, -bb[1] + y))
        made.cut(put(p["cs"]))
        made.cut(put(label_for(p)), "engrave")
    n_a = sum(1 for p in pieces if p["kind"] == "A")
    n_b = len(pieces) - n_a
    made.notes.append(f"{len(pieces)} pieces ({n_a} across, A; {n_b} along the sides, B) on {n_sheets} sheet{'s' if n_sheets != 1 else ''} "
                      f"of {s['sheet_w']:g} x {s['sheet_h']:g} mm" + (f", each next sheet {step:g} mm further right" if n_sheets > 1 else "") +
                      f". The model is {s['size']:g} mm at its longest.")
    made.notes.append("Putting it together: stand the A pieces up in order (A1 at one end), slots pointing up, then push each B piece "
                      "down over them, its slots onto theirs. The 3D view shows it put together.")
    made.notes.append(f"Slots are your {t:g} mm material less your {s['kerf']:g} mm kerf, for a snug push fit. Cut one A and one B "
                      "and try them first: too tight, lower the kerf; too loose, raise it.")
    if dropped:
        made.notes.append(f"{dropped} small slice{'s' if dropped != 1 else ''} that didn't cross any other piece {'were' if dropped != 1 else 'was'} left out.")
    if too_big:
        made.warnings.append(f"{len(too_big)} piece{'s are' if len(too_big) != 1 else ' is'} bigger than the sheet. Make the model smaller or the sheet bigger.")
    return made


# ----------------------------------------------------------------------------
# Drawer dividers
# ----------------------------------------------------------------------------
def divider_strips(s):
    """The strips as flat shapes: the long ones (slotted from the top) and the short ones (slotted from the bottom)."""
    L, W, H = s["length"] - 1.0, s["width"] - 1.0, s["height"]
    rows, cols = int(s["rows"]), int(s["cols"])
    w = s["material"] - s["kerf"]
    long_ = CS.square((L, H)).translate((-L / 2, 0))
    for c in range(1, cols):
        x = -s["length"] / 2 + c * s["length"] / cols
        long_ = long_ - CS.square((w, H / 2 + 1)).translate((x - w / 2, H / 2))
    short = CS.square((W, H)).translate((-W / 2, 0))
    for r in range(1, rows):
        y = -s["width"] / 2 + r * s["width"] / rows
        short = short - CS.square((w, H / 2 + 1)).translate((y - w / 2, -1))
    return long_, rows - 1, short, cols - 1


def dividers(s, output):
    made = Made()
    rows, cols = int(s["rows"]), int(s["cols"])
    if rows * cols < 2:
        made.warnings.append("Choose more than one row or column, so there's something to divide.")
        return made
    L, W, H = s["length"], s["width"], s["height"]
    cell = f"{L / cols:.0f} x {W / rows:.0f} mm"
    if output == "3d":
        return divider_tray(s, made, L, W, H, rows, cols)
    long_, n_long, short, n_short = divider_strips(s)
    y = 0.0
    for k in range(n_long):
        made.cut(long_.translate((0, y)))
        y += H + 4
    for k in range(n_short):
        made.cut(short.translate((0, y)))
        y += H + 4
    made.notes.append(f"{n_long} long strip{'s' if n_long != 1 else ''} (slots at the top) and {n_short} short one{'s' if n_short != 1 else ''} "
                      f"(slots at the bottom) push together into a grid that fills a {L:g} x {W:g} mm drawer: {rows * cols} spaces of about {cell}.")
    made.notes.append(f"Slots are your {s['material']:g} mm material less your {s['kerf']:g} mm kerf, for a snug fit.")
    return made


DIVIDER_T = 2.0          # mm: the divider plates
RIB_DEEP, RIB_W = 1.2, 1.6   # the ribs inside the walls that hold the dividers upright
FLOOR = 1.6


def _hulled(plan, height, bottom=0.4):
    """A rounded outline pulled up `height` with a 45 degree chamfer round its bottom edge (prints without support)."""
    return manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean(
        [plan.offset(-bottom, manifold3d.JoinType.Round).extrude(0.01), plan.extrude(height - bottom).translate((0, 0, bottom))],
        manifold3d.OpType.Add))


def divider_tray(s, made, L, W, H, rows, cols):
    """A printed drawer tray: rounded walls with ribs inside every `step` mm, and divider plates that slot between the ribs
    wherever you want them (and cross each other half way). The tray and the plates print on separate plates."""
    from . import calibrate
    fit = float(calibrate.current()["fit"])
    wall, step, r = s["wall"], s["step"], 6.0
    groove = DIVIDER_T + 2 * fit                          # the gap between two ribs (your push fit each side): slides in, stays upright
    Lo, Wo = L - 1.0, W - 1.0                             # 0.5 mm spare all round in the drawer
    Li, Wi = Lo - 2 * wall, Wo - 2 * wall
    if Li < 2 * step or Wi < step:
        made.warnings.append("The drawer is too small for a tray with dividers. Make it bigger.")
        return made
    plan = makers.rounded_rect(Lo, Wo, r)
    tray = makers.soft_extrude(plan, H, 0.0, 1.2) ^ _hulled(plan, H + 1)
    tray = tray - extrude(makers.rounded_rect(Li, Wi, max(0.6, r - wall)), H + 1, FLOOR)
    # ribs: pairs standing out of the walls, each pair holding one groove; a groove every `step` mm
    rib_h = H - FLOOR - 2.0
    xs = [-Li / 2 + k * step for k in range(1, int(Li // step)) if abs(-Li / 2 + k * step) < Li / 2 - step / 2]
    ys = [-Wi / 2 + k * step for k in range(1, int(Wi // step)) if abs(-Wi / 2 + k * step) < Wi / 2 - step / 2]
    ribs = []
    for x in xs:
        for side in (-1, 1):
            for d in (-1, 1):
                cx = x + d * (groove / 2 + RIB_W / 2)
                y0 = Wi / 2 - RIB_DEEP if side > 0 else -Wi / 2 - 0.5        # (0.5 mm into the wall, so it joins)
                ribs.append(manifold3d.Manifold.cube((RIB_W, RIB_DEEP + 0.5, rib_h)).translate((cx - RIB_W / 2, y0, FLOOR - 0.01)))
    if rows > 1:
        for y in ys:
            for side in (-1, 1):
                for d in (-1, 1):
                    cy = y + d * (groove / 2 + RIB_W / 2)
                    x0 = Li / 2 - RIB_DEEP if side > 0 else -Li / 2 - 0.5
                    ribs.append(manifold3d.Manifold.cube((RIB_DEEP + 0.5, RIB_W, rib_h)).translate((x0, cy - RIB_W / 2, FLOOR - 0.01)))
    if ribs:
        tray = tray + manifold3d.Manifold.batch_boolean(ribs, manifold3d.OpType.Add)
    # a label tab on the front, in the accent colour: its underside slopes at 45 degrees so it prints without support
    tab_w, tab_h, tab_out = min(36.0, Lo * 0.3), min(10.0, H * 0.4), 1.2
    z0, y0 = H - tab_h - 3.0, -Wo / 2 + 0.01
    label = manifold3d.Manifold.hull(manifold3d.Manifold.batch_boolean([
        manifold3d.Manifold.cube((tab_w, 0.01, tab_h)).translate((-tab_w / 2, y0 - 0.01, z0)),                  # on the wall
        manifold3d.Manifold.cube((tab_w, tab_out, tab_h - tab_out)).translate((-tab_w / 2, y0 - tab_out, z0 + tab_out))],
        manifold3d.OpType.Add))
    label = label - tray
    # where the dividers start: the grooves nearest an even split (you can move them to any other groove later)
    pick = lambda spots, n, span: sorted({min(spots, key=lambda q: abs(q - (-span / 2 + k * span / n))) for k in range(1, n)})   # noqa: E731
    at_x = pick(xs, cols, Li) if cols > 1 and xs else []
    at_y = pick(ys, rows, Wi) if rows > 1 and ys else []
    Hd = H - FLOOR - 1.0                                  # a plate stands 1 mm below the rim
    half = Hd / 2
    cut_w = DIVIDER_T + 2 * fit
    cross_len, long_len = Wi - 2 * (fit + 0.1), Li - 2 * (fit + 0.1)   # wall to wall, through the grooves, with room each end
    # a plate across the tray (drawn in its own plane: along it, up it), slots from the top where long plates cross
    def plate_across(with_tab):
        cs = CS.square((cross_len, Hd)).translate((-cross_len / 2, 0))
        for y in at_y:
            cs = cs - CS.square((cut_w, half + 0.01)).translate((y - cut_w / 2, Hd - half))
        tab = CS()
        if with_tab:                                     # a finger tab to lift it out, in the middle of the first space
            edges = [-Wi / 2] + list(at_y) + [Wi / 2]
            mid = (edges[0] + edges[1]) / 2
            tab = (makers.rounded_rect(16.0, 12.0, 5.0).translate((mid, Hd)) ^ CS.square((16.0, 6.0)).translate((mid - 8.0, Hd)))
        return cs, tab
    def plate_along():
        cs = CS.square((long_len, Hd)).translate((-long_len / 2, 0))
        for x in xs:                                     # slots from the bottom at every groove, so the cross plates can move
            cs = cs - CS.square((cut_w, half + 0.01)).translate((x - cut_w / 2, -0.01))
        return cs
    slot_div, slot_tab = s.get("divider_slot", 2), s.get("tab_slot", 3)
    tray_parts = [(s["slot"], tray, "tray"), (slot_tab, label, "label tab")]
    plates_flat, preview = [], list(tray_parts)
    for k, x in enumerate(at_x):
        cs, tab = plate_across(True)
        plates_flat.append(("across", cs, tab))
        stand = cs.extrude(DIVIDER_T).translate((0, 0, -DIVIDER_T / 2)).rotate((90, 0, 90)).translate((x, 0, FLOOR))
        preview.append((slot_div, stand, f"divider {k + 1}"))
        if not tab.is_empty():
            preview.append((slot_tab, tab.extrude(DIVIDER_T).translate((0, 0, -DIVIDER_T / 2)).rotate((90, 0, 90)).translate((x, 0, FLOOR)), f"tab {k + 1}"))
    for k, y in enumerate(at_y):
        cs = plate_along()
        plates_flat.append(("along", cs, CS()))
        stand = cs.extrude(DIVIDER_T).translate((0, 0, -DIVIDER_T / 2)).rotate((90, 0, 0)).translate((0, y, FLOOR))
        preview.append((slot_div, stand, f"long divider {k + 1}"))
    # printing: the tray on its own plate, the dividers lying flat on another, in a column
    made.solids = list(tray_parts)
    parts, yy = [], 0.0
    for k, (kind, cs, tab) in enumerate(plates_flat):
        b = union(cs, tab).bounds()
        off = (-(b[0] + b[2]) / 2, yy - b[1])
        parts.append((slot_div, cs.translate(off).extrude(DIVIDER_T), f"{kind} divider {k + 1}"))
        if not tab.is_empty():
            parts.append((slot_tab, tab.translate(off).extrude(DIVIDER_T), f"tab {k + 1}"))
        yy += (b[3] - b[1]) + 6.0
    if parts:
        made.plates = [{"id": "tray", "title": "Tray", "objects": [{"name": "tray", "parts": list(tray_parts)}]},
                       {"id": "dividers", "title": "Dividers", "objects": [{"name": "dividers", "parts": parts}]}]
        span = max(sol.bounding_box()[3] - sol.bounding_box()[0] for _, sol, _ in parts)
        shift = (Lo / 2 + 10 + span / 2, -yy / 2, 0.0)           # (beside the tray, for the checks; the files use the plates)
        made.solids = made.solids + [(sl, sol.translate(shift), n) for sl, sol, n in parts]
    made.preview = preview
    made.view = 0.55
    n_sp = (len(at_x) + 1) * (len(at_y) + 1)
    made.notes.append(f"A tray for a {L:g} x {W:g} mm drawer (0.5 mm spare all round) with {len(at_x) + len(at_y)} dividers making "
                      f"{n_sp} spaces. Ribs inside the walls every {step:g} mm hold a divider wherever you want it: lift it out by "
                      "its tab and drop it into another groove.")
    made.notes.append("The tray and the dividers are on separate plates: print the tray upright, the dividers lying flat.")
    if Lo > 250 or Wo > 250:
        made.notes.append("The tray is bigger than many printers' beds: check yours, or make two smaller trays.")
    return made


TEMPLATES = {
    "slot_model": {
        "title": "Slot-together model", "group": "Laser only", "outputs": ["laser"], "build": slot_model, "needs_folder": True,
        "about": "Turn any model into a laser-cut 3D puzzle: flat pieces with slots that push together, every piece labelled.",
        "fields": [F("model", "Model", "model", "sample:dino"), MM("size", "Longest side", 200, 60, 600),
                   F("across", "Pieces across", "number", 9, min=2, max=30, step=1), F("sides", "Pieces along the sides", "number", 2, min=1, max=6, step=1),
                   F("side_spread", "Spread the side pieces (% of the width)", "number", 25, min=10, max=90, step=5),
                   MM("material", "Material thickness", 3, 1, 12, step=0.1), MM("kerf", "Kerf (laser cut width)", 0.1, 0, 0.5, step=0.01),
                   MM("sheet_w", "Sheet width", 400, 100, 1500), MM("sheet_h", "Sheet height", 300, 100, 1500),
                   SLOT("slot", "Across pieces (3D view)", 1), SLOT("side_slot", "Side pieces (3D view)", 3)]},
    "dividers": {
        "title": "Drawer dividers", "group": "Boxes and storage", "outputs": ["laser", "3d"], "build": dividers,
        "about": "Dividers that fill a drawer edge to edge: slot-together laser strips, or a printed tray whose dividers lift out and move to any groove.",
        "fields": [MM("length", "Drawer inside length", 210, 60, 1000), MM("width", "Drawer inside width", 140, 40, 800),
                   MM("height", "Divider height", 32, 15, 200), F("cols", "Spaces along", "number", 3, min=1, max=12, step=1),
                   F("rows", "Spaces across", "number", 2, min=1, max=12, step=1),
                   makers.only(MM("material", "Material thickness", 3, 1, 12, step=0.1), "laser"),
                   makers.only(MM("kerf", "Kerf (laser cut width)", 0.1, 0, 0.5, step=0.01), "laser"),
                   makers.only(MM("wall", "Wall thickness", 3.0, 1.6, 5, step=0.1), "3d"),
                   makers.only(MM("step", "A groove every", 20, 10, 60), "3d"),
                   SLOT("slot", "Tray colour (3D) / filament", 1),
                   makers.only(SLOT("divider_slot", "Divider colour", 2), "3d"), makers.only(SLOT("tab_slot", "Tab colour", 3), "3d")]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
