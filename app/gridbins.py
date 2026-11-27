"""The maker library: modular grid storage on the open 42 mm grid (works with Gridfinity baseplates and bins).

Bins sit in a baseplate's pockets and stack on each other; sizes are whole grid squares (42 mm) and height units (7 mm).
"""
from __future__ import annotations

import manifold3d

from . import boxes, makers
from .makers import CS, CHECK, CHOICE, MM, SLOT, TEXT, F, FONT, Made, extrude, rounded_rect, size_of, union

M = manifold3d.Manifold
PITCH, UNIT_H = 42.0, 7.0
BIN_GAP = 0.5                                                  # each bin is 0.5 mm smaller than its squares
FOOT_R_TOP = 3.75


def slab(w, d, r, z):
    return extrude(rounded_rect(w, d, max(0.01, r)), 0.01, z)


def foot(w=PITCH - BIN_GAP):
    """One grid foot: 0.8 mm at 45 degrees, 1.8 mm straight up, 2.15 mm at 45 degrees (4.75 mm tall)."""
    b0 = w - 2 * (0.8 + 2.15)
    b1 = b0 + 1.6
    lower = M.batch_hull([slab(b0, b0, FOOT_R_TOP - 2.95, 0), slab(b1, b1, FOOT_R_TOP - 2.15, 0.79)])
    middle = M.batch_hull([slab(b1, b1, FOOT_R_TOP - 2.15, 0.79), slab(b1, b1, FOOT_R_TOP - 2.15, 2.6)])
    upper = M.batch_hull([slab(b1, b1, FOOT_R_TOP - 2.15, 2.59), slab(w, w, FOOT_R_TOP, 4.74)])
    return lower + middle + upper


def grid_bin(s, output):
    made = Made()
    nx, ny, nu = int(s["units_x"]), int(s["units_y"]), int(s["units_h"])
    W, D = PITCH * nx - BIN_GAP, PITCH * ny - BIN_GAP
    H = UNIT_H * nu
    wall = s["wall"]
    feet = []
    for i in range(nx):
        for j in range(ny):
            cx, cy = -PITCH * nx / 2 + PITCH * (i + 0.5), -PITCH * ny / 2 + PITCH * (j + 0.5)     # the middle of each grid square
            f = foot().translate((cx, cy, 0))
            if s["magnets"]:
                for mx in (-13, 13):
                    for my in (-13, 13):
                        f = f - M.cylinder(2.4 + 0.01, 3.25, 3.25, 32).translate((cx + mx, cy + my, -0.01))
            feet.append(f)
    outer = rounded_rect(W, D, FOOT_R_TOP)
    body = makers.union_solids(feet) + extrude(outer, H - 4.75, 4.75)
    floor_top = 4.75 + s["floor"]
    inner = outer.offset(-wall, manifold3d.JoinType.Round)
    body = body - extrude(inner, H - floor_top + 0.01, floor_top)
    # the stacking lip: a rim above the walls whose inside slopes like a foot, so another bin sits on top
    if s["lip"]:
        lip_h = 4.4
        ring = extrude(outer, lip_h, H)
        socket = M.batch_hull([slab(W - 5.2, D - 5.2, FOOT_R_TOP - 2.6, H), slab(W - 1.4, D - 1.4, FOOT_R_TOP - 0.7, H + lip_h - 0.7 - 1.8)]) + \
            M.batch_hull([slab(W - 1.4, D - 1.4, FOOT_R_TOP - 0.7, H + lip_h - 0.7 - 1.8), slab(W - 1.4, D - 1.4, FOOT_R_TOP - 0.7, H + lip_h - 0.7)]) + \
            M.batch_hull([slab(W - 1.4, D - 1.4, FOOT_R_TOP - 0.7, H + lip_h - 0.7), slab(W + 0.01, D + 0.01, FOOT_R_TOP, H + lip_h + 0.01)])
        body = body + (ring - socket - extrude(inner, lip_h + 1, H - 0.5))
    # dividers across
    n_div = int(s["dividers"])
    iw = W - 2 * wall
    for k in range(1, n_div + 1):
        x = -iw / 2 + iw * k / (n_div + 1)
        body = body + M.cube((1.2, D - 2 * wall + 0.2, H - floor_top), True).translate((x, 0, floor_top + (H - floor_top) / 2))
    # a label shelf along the back, and a scooped front so small things slide out
    if s["label"]:                                            # a shelf along the back top, held up by a 45 degree brace
        iw2 = W - 2 * wall
        y1 = D / 2 - wall
        profile = makers.poly([(y1 - 12, H - 1.2), (y1, H - 1.2), (y1, H - 13.2), (y1 - 1.0, H - 13.2)]).offset(0, manifold3d.JoinType.Miter)
        shelf = union(profile, CS.square((12, 1.2)).translate((y1 - 12, H - 1.2)))
        tab = shelf.extrude(iw2).transform([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]]).translate((-iw2 / 2, 0, 0))
        body = body + tab
    if s["scoop"]:
        r = min(H - floor_top, D) * 0.4
        fill = (M.cube((W - 2 * wall, r, r)) - M.cylinder(W, r, r, 48).rotate((0, 90, 0)).translate((0, r, r))).translate((-(W - 2 * wall) / 2, -D / 2 + wall, floor_top))
        body = body + fill
    made.add(s["slot"], body, "bin")
    if s["text"].strip() and s["label"]:
        words = boxes.label(s["text"], s["font"], CS.square((W - 2 * wall - 4, 9), True), 7)
        if not words.is_empty():
            made.add(s["text_slot"], extrude(words, 0.6, H).translate((0, D / 2 - wall - 6, 0)), "label")
    made.notes.append(f"A {nx} x {ny} bin, {nu} units tall ({H:g} mm, plus the stacking lip). It sits in any 42 mm grid baseplate "
                      "(Gridfinity) and stacks on other bins." + (" Push 6 x 2 mm magnets into the holes underneath." if s["magnets"] else ""))
    return made


POCKET_R = (1.15, 1.85, 4.0)       # the socket's corners at its bottom, its step and its top (the published profile)
MAGNET_D, MAGNET_DEEP = 6.5, 2.4


def socket(z0=0.0, drop=0.0):
    """One socket of the baseplate: 0.7 mm out at 45 degrees, 1.8 mm straight up, 2.15 mm out at 45 degrees (4.65 mm), from
    36.3 mm across at the bottom to 42 mm at the top. `drop`: a straight bit under it, so a bin's 4.75 mm foot rests on the
    slopes and not on a solid floor."""
    w = PITCH
    b0, b1 = w - 2 * 2.85, w - 2 * 2.15
    parts = [M.batch_hull([slab(b0, b0, POCKET_R[0], -0.01), slab(b1, b1, POCKET_R[1], 0.7)]),
             M.batch_hull([slab(b1, b1, POCKET_R[1], 0.69), slab(b1, b1, POCKET_R[1], 2.5)]),
             M.batch_hull([slab(b1, b1, POCKET_R[1], 2.49), slab(w + 0.01, w + 0.01, POCKET_R[2], 4.66)])]
    if drop > 0:
        parts.append(extrude(rounded_rect(b0, b0, POCKET_R[0]), drop + 0.02, -drop - 0.01))
    return M.batch_boolean(parts, manifold3d.OpType.Add).translate((0, 0, z0 + drop))


def grid_baseplate(s, output):
    made = Made()
    nx, ny = int(s["units_x"]), int(s["units_y"])
    W, D = PITCH * nx, PITCH * ny
    rim = max(0.0, float(s.get("rim", 4.0)))
    magnets = bool(s["magnets"])
    floored = magnets or s.get("style", "floor") == "floor"
    base = 3.0 if magnets else 1.6 if floored else 0.0  # a floor under the sockets (with magnets, deep enough for their holes)
    drop = 0.6 if floored else 0.0                     # (bins are 0.5 mm smaller than their squares, so they sit 0.25 lower)
    top = base + drop + 4.65
    plan = rounded_rect(W + 2 * rim, D + 2 * rim, 4.0 + rim)
    plate = makers.soft_extrude(plan, top, 0.0, min(1.0, rim * 0.3)) if rim > 0 else extrude(plan, top)
    plate = plate ^ M.hull(M.batch_boolean([plan.offset(-0.5, manifold3d.JoinType.Round).extrude(0.01),
                                            plan.extrude(top - 0.5).translate((0, 0, 0.5))], manifold3d.OpType.Add))
    cells = [(-W / 2 + PITCH * (i + 0.5), -D / 2 + PITCH * (j + 0.5)) for i in range(nx) for j in range(ny)]
    pockets = [socket(base, drop).translate((cx, cy, 0)) for cx, cy in cells]
    if magnets:                                        # four magnet holes in each socket's floor, 26 mm apart
        for cx, cy in cells:
            for mx in (-13, 13):
                for my in (-13, 13):
                    pockets.append(M.cylinder(MAGNET_DEEP + 0.02, MAGNET_D / 2, MAGNET_D / 2, 40).translate((cx + mx, cy + my, base - MAGNET_DEEP)))
    plate = plate - M.batch_boolean(pockets, manifold3d.OpType.Add)
    made.add(s["slot"], plate, "baseplate")
    # the picture: a few bins sitting in it (not printed), so you can see what it is for
    try:
        shown = []
        picks = [(0, 0, 1, 1, 6, 5), (1, ny - 1, 1, 1, 4, 6), (nx - 1, 0, 1, 1, 5, 7)] if nx * ny >= 4 else [(0, 0, 1, 1, 5, 6)]
        for i, j, ux, uy, uh, slot in picks:
            if i >= nx or j >= ny:
                continue
            bs = makers.clean_settings("grid_bin", {"units_x": ux, "units_y": uy, "units_h": uh, "label": False, "lip": True})
            b = grid_bin(bs, "3d")
            for _, sol, _ in b.solids:
                bb = sol.bounding_box()
                cx, cy = cells[i * ny + j]
                shown.append((slot, sol.translate((cx - (bb[0] + bb[3]) / 2, cy - (bb[1] + bb[4]) / 2, base + drop - bb[2])),
                              "a bin (not printed)"))
        made.preview = list(made.solids) + shown
    except Exception:                                  # noqa: BLE001 - the picture is a nice extra, never a reason to fail
        made.preview = None
    made.view = 0.4
    if W + 2 * rim > 256.0 or D + 2 * rim > 256.0:
        made.warnings.append("This baseplate is bigger than many printers' beds. Make it in pieces that sit side by side (each up to 5 x 5).")
    made.notes.append(f"A {nx} x {ny} baseplate ({W + 2 * rim:g} x {D + 2 * rim:g} mm with its rim). Measure your drawer and divide by 42 "
                      "for how many squares fit; the rim is extra.")
    if magnets:
        made.notes.append(f"Magnet holes ({MAGNET_D:g} x {MAGNET_DEEP:g} mm, four per square) open from the top: press 6 x 2 mm magnets in "
                          "(a dot of glue keeps them), all the same way up.")
    return made


TEMPLATES = {
    "grid_bin": {
        "title": "Grid storage bin", "group": "Boxes and storage", "outputs": ["3d"], "build": grid_bin,
        "about": "A bin on the 42 mm storage grid (works with Gridfinity): any size in squares and height units, with dividers, a label shelf, a scooped front and magnet holes.",
        "fields": [F("units_x", "Squares across", "number", 2, min=1, max=6, step=1), F("units_y", "Squares deep", "number", 1, min=1, max=6, step=1),
                   F("units_h", "Height units (7 mm each)", "number", 6, min=2, max=15, step=1), F("dividers", "Dividers across", "number", 0, min=0, max=8, step=1),
                   CHECK("label", "A label shelf at the back", True), CHECK("scoop", "A scooped front", True), CHECK("lip", "A stacking lip", True),
                   CHECK("magnets", "Magnet holes underneath", False), MM("wall", "Wall thickness", 1.2, 0.8, 3, step=0.1), MM("floor", "Floor thickness", 1.2, 0.8, 4, step=0.1),
                   TEXT("", label="Label (optional)"), FONT("Fredoka Bold"), SLOT("slot", "Filament", 6), SLOT("text_slot", "Label colour", 1)]},
    "grid_baseplate": {
        "title": "Grid storage baseplate", "group": "Boxes and storage", "outputs": ["3d"], "build": grid_baseplate,
        "about": "A baseplate on the 42 mm storage grid (works with Gridfinity) that bins click into. Sized in squares to fit your drawer.",
        "fields": [F("units_x", "Squares across", "number", 4, min=1, max=6, step=1), F("units_y", "Squares deep", "number", 3, min=1, max=6, step=1),
                   MM("rim", "A rim round the outside (0 = none)", 4, 0, 15),
                   CHOICE("style", "Underneath", "floor", {"floor": "A solid floor (sturdier, looks finished)", "open": "Open (least plastic)"}),
                   CHECK("magnets", "Magnet holes (makes it thicker)", False), SLOT("slot", "Filament", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
