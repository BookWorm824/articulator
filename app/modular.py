"""Modular storage cubes (the plan: articulator-plan-makers.md, Batch 11): open cubes on a grid that clip together
side by side and on top of each other with little bow-tie keys, and drawers that fit any one cell.

The keys and drawers use your printer's calibrated push-fit gap, which never grows with the size of the cube.
"""
from __future__ import annotations

import manifold3d

from . import makers
from .makers import CHECK, CHOICE, CS, MM, SLOT, TEXT, FONT, F, Made, extrude, union, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
WALL = 3.6            # outside walls: thick enough for a key slot with plastic behind it
INNER = 2.0           # walls between cells
SLOT_IN, SLOT_OUT, SLOT_D = 5.0, 8.0, 2.0      # a key slot: 5 mm wide at the surface, 8 mm inside, 2 mm deep


def fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


def dovetail(narrow, wide, depth):
    """A dovetail's cross-section: narrow at y = 0 (the surface), wide at y = depth."""
    return makers.poly([(-narrow / 2, 0), (narrow / 2, 0), (wide / 2, depth), (-wide / 2, depth)])


def key_section(g):
    """The bow-tie key that joins two slots facing each other, a gap smaller than the slots all round."""
    top = dovetail(SLOT_IN, SLOT_OUT, SLOT_D).offset(-g, manifold3d.JoinType.Miter)
    return union(top, top.mirror((0, 1)), CS.square((SLOT_IN - 2 * g, 0.4), True))


def cube(s):
    """The cube as it prints: lying on its back, its open front facing up. x across, y up (as it stands), z out the front."""
    U, D, cols, rows = s["unit"], s["depth"], int(s["cols"]), int(s["rows"])
    W, H = cols * U, rows * U
    body = M.cube((W, H, D)) - M.cube((W - 2 * WALL, H - 2 * WALL, D)).translate((WALL, WALL, WALL))
    for c in range(1, cols):
        body = body + M.cube((INNER, H - 2 * WALL, D - WALL)).translate((c * U - INNER / 2, WALL, WALL))
    for r in range(1, rows):
        body = body + M.cube((W - 2 * WALL, INNER, D - WALL)).translate((WALL, r * U - INNER / 2, WALL))
    # key slots, one per cell along each outside face, running from front to back
    tail = dovetail(SLOT_IN, SLOT_OUT, SLOT_D)
    cuts = []
    for c in range(cols):
        x = c * U + U / 2
        cuts.append(extrude(tail.translate((x, 0)), D + 2, -1))                       # underneath
        cuts.append(extrude(tail.mirror((0, 1)).translate((x, H)), D + 2, -1))        # on top
    for r in range(rows):
        y = r * U + U / 2
        cuts.append(extrude(tail.rotate(-90).translate((0, y)), D + 2, -1))          # left side
        cuts.append(extrude(tail.rotate(90).translate((W, y)), D + 2, -1))           # right side
    return makers.round_top_auto(body - M.batch_boolean(cuts, manifold3d.OpType.Add), 0.5), W, H


def drawer(s, g):
    """A drawer for one cell, standing up as it prints, open top; its front is flush with the cube."""
    U, D = s["unit"], s["depth"]
    inside_w = U - 2 * WALL                                      # the smallest cell opening (a corner cell)
    w, h, d = inside_w - 2 * (g + 0.25), inside_w - 2 * (g + 0.25), D - WALL - 1.0
    wall = 1.6
    box = M.cube((w, d, h)) - M.cube((w - 2 * wall, d - 2 * wall, h)).translate((wall, wall, 1.2))
    notch = M.cylinder(wall + 2, 9, 9, 48).rotate((90, 0, 0)).translate((w / 2, wall + 1, h))
    return makers.round_top_auto(box, 0.5) - notch, (w, d, h)


def modular_cube(s, output, folder=None, bed=None):
    from . import project
    made = Made()
    g = fit()
    bed = bed or (256.0, 256.0, 256.0)
    body, W, H = cube(s)
    n_cells = int(s["cols"]) * int(s["rows"])
    items = [{"id": "cube", "solids": [body], "qty": 1, "colored": [(s["slot"], body)]}]
    if s["drawers"] > 0:
        dr, (w, d, h) = drawer(s, g)
        colored = [(s["drawer_slot"], dr)]
        if s["text"].strip():
            from .holders import words_on
            words = words_on(s["text"], s["font"], w * 0.7, h * 0.3, h * 0.22)
            if not words.is_empty():
                colored.append((s["text_slot"], extrude(words, 0.8).rotate((90, 0, 0)).translate((w / 2, 0, h * 0.4))))
        items.append({"id": "drawer", "solids": [c for _, c in colored], "qty": min(int(s["drawers"]), n_cells), "colored": colored})
    if s["keys"] > 0:
        key = extrude(key_section(g), s["key_len"])
        items.append({"id": "key", "solids": [key], "qty": int(s["keys"]), "colored": [(s["slot"], key)]})
    plates = project.pack(items, bed)
    made.plates = []
    for k, plate in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in plate["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for plate in made.plates for o in plate["objects"] for part in o["parts"]]
    if any(p.get("too_big") for p in plates):
        made.warnings.append("The cube is bigger than your printer's bed. Use fewer cells or smaller ones.")
    made.notes.append(f"A cube {W:g} x {H:g} mm and {s['depth']:g} mm deep with {n_cells} cell{'s' if n_cells > 1 else ''}. It prints lying on its back "
                      "with no supports. Stand cubes side by side or on top of each other and slide a bow-tie key into the slots where they meet.")
    made.notes.append(f"Keys and drawers are {g:.2f} mm smaller all round than their slots and cells (your push-fit gap; drawers get a little more "
                      "so they slide easily). That gap stays the same whatever size the cube is.")
    return made


TEMPLATES = {
    "modular_cube": {
        "title": "Modular storage cubes", "group": "Boxes and storage", "outputs": ["3d"], "build": modular_cube, "needs_folder": True,
        "about": "Open storage cubes on a grid that clip together side by side and stacked, with drawers that slide into any cell.",
        "fields": [MM("unit", "Cell size", 80, 40, 160), F("cols", "Cells across", "number", 1, min=1, max=4, step=1),
                   F("rows", "Cells up", "number", 1, min=1, max=4, step=1), MM("depth", "Depth", 100, 40, 250),
                   F("drawers", "Drawers", "number", 1, min=0, max=16, step=1), F("keys", "Joining keys", "number", 4, min=0, max=24, step=1),
                   MM("key_len", "Key length", 20, 8, 60),
                   when(TEXT("", label="Label on the drawer (optional)"), drawers=[str(k) for k in range(1, 17)]),
                   when(FONT("Fredoka Bold"), drawers=[str(k) for k in range(1, 17)]),
                   SLOT("slot", "Cube colour", 1), SLOT("drawer_slot", "Drawer colour", 3), SLOT("text_slot", "Label colour", 2)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
