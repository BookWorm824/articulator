"""Articulator - food trinket boxes: a box shaped like a food, whose top is the lid (group D, 4 December 2026).

The first food is the owner's pick: a donut. The iced top half (raised icing with rounded drips, and sprinkles) is the
lid; the plain dough bottom half is the base. The lid screws on (a two-start thread hidden inside, under one turn to
open) or lifts off. Both parts print standing as they are used, with no supports: the bottom is flattened where every
side still leans 45 degrees or less, every ceiling inside slopes at 45 degrees, the thread's teeth lean 40 degrees, and
the icing's drip edges are cut back at 45 degrees. Fits come from the printer's push fit and never scale.

Brief: research/food-trinket-box-art-direction.md. Idea: Reel 41 in research/ideas-from-reels.md.

How it is built: the donut's cross-section (a puffy ring: an ellipse turned round the middle) is worked out in 2D, with
radius across and height up, split into lid and base along a line that runs round the hole low down and up a 45-degree
cone on the outside, and turned round (revolve). The thread and the icing are added in 3D.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

from . import makers
from .makers import CHOICE, CS, MM, SLOT, F, Made, when

M = manifold3d.Manifold
GROUP = "Boxes and storage"
SEG = 240                # round the ring
WALL = 2.4               # the donut's walls (mm)
FLOOR = 2.0              # the base's floor (mm)
HTH = 7.0                # how tall the thread (or the lift-off lid's skirt) is (mm)
DEPTH = 1.2              # the thread's teeth: how far they stand out (mm)
PITCH = 4.0              # from one tooth to the next (mm)
STARTS = 2               # two threads side by side: the lid comes off in under one turn
SKIRT = 2.0              # the lid's skirt behind the teeth (mm)
RING = 1.0               # the base's ring behind its thread (mm)
ICING = 1.4              # how far the icing stands out from the dough (mm)
EMBED = 0.6              # how far the icing goes into the dough (it replaces it there)
STEP = 0.25              # the 45-degree ceilings are worked out on rows this far apart (mm)


def _fit():
    from . import calibrate
    try:
        return float(calibrate.current()["fit"])
    except Exception:
        return 0.15


# ----------------------------------------------------------------------------
# The donut's size and its cross-section
# ----------------------------------------------------------------------------
def donut_size(across, hole, height):
    """(R, a, b, z_cut): the tube's middle is R from the centre, it is a wide and b tall either side of its middle (an
    ellipse), and its bottom is cut flat at z_cut, where its sides lean 45 degrees (so nothing below that overhangs)."""
    R = (across + hole) / 4.0
    a = (across - hole) / 4.0

    def tall(b):
        return b + b * b / math.hypot(a, b)
    lo, hi = 1.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tall(mid) < height else (lo, mid)
    b = (lo + hi) / 2
    return R, a, b, -b * b / math.hypot(a, b)


def _ellipse(cx, cz, ea, eb, n=360):
    return makers.poly([(cx + ea * math.cos(2 * math.pi * k / n), cz + eb * math.sin(2 * math.pi * k / n)) for k in range(n)])


def _rect(r0, z0, r1, z1):
    return makers.poly([(r0, z0), (r1, z0), (r1, z1), (r0, z1)])


def cavity(R, a, b, z_floor):
    """The hollow inside the whole donut, in 2D: inside the walls, above the floor, and with every ceiling sloping at 45
    degrees or less (worked out from the top down: going down, the hollow may only widen 1 mm for every 1 mm)."""
    ai, bi = a - WALL, b - WALL
    zs = np.arange(bi, z_floor - 1e-9, -STEP)
    if len(zs) < 2 or ai <= 0:
        return CS()
    zs[-1] = z_floor
    w = np.zeros(len(zs))
    for k, z in enumerate(zs):
        inside = ai * math.sqrt(max(0.0, 1 - (z / bi) ** 2))
        w[k] = inside if k == 0 else min(inside, w[k - 1] + (zs[k - 1] - z))
    right = [(R + wk, z) for wk, z in zip(w, zs) if wk > 1e-3]
    if len(right) < 2:
        return CS()
    left = [(2 * R - r, z) for r, z in reversed(right)]          # the hole side, mirrored round the tube's middle
    return makers.poly(right + left)


def sections(R, a, b, z_cut, lid="screw", fit=0.15):
    """The lid and the base in 2D (radius across, height up), and the numbers the thread needs:
    (lid, base, r_skirt, gap). r_skirt is the radius of the lid skirt's outside (the thread's root)."""
    tube = _ellipse(R, 0.0, a, b) ^ _rect(0.0, z_cut, R + a + 1, b + 1)
    hollow = cavity(R, a, b, z_cut + FLOOR)
    gap = fit + (0.25 if lid == "screw" else 0.15)              # round the thread or the skirt (never scaled)
    r_o = R + a
    rs = r_o - WALL - RING - DEPTH - gap                       # the lid skirt's outside
    big = 400.0
    # the lid: everything inside the hole side down to the thread's bottom, and outside the skirt above a 45-degree cone
    lid_zone = makers.poly([(0.0, -HTH), (rs, -HTH), (rs, 0.0), (rs + big, big), (0.0, big)])
    # what stays solid in the lid where the hollow would be: the skirt, and a band along the cone up to the outer wall
    keep_lid = makers.poly([(rs - SKIRT, -HTH), (rs, -HTH), (rs, 0.0), (rs + big, big), (rs + big, big + 3.0),
                            (rs - SKIRT, 3.0)])
    lid2d = (tube ^ lid_zone) - (hollow - keep_lid)
    # the base: the rest, with the printer's fit where they meet; the ring round the thread, its underside at 45 degrees
    ring = makers.poly([(rs + gap, -HTH), (rs + gap + big, -HTH - big), (rs + gap + big, big), (rs + gap, big)])
    base2d = (tube - lid_zone.offset(fit, manifold3d.JoinType.Miter)) - (hollow - ring)
    return lid2d, base2d, rs, gap


def _turn(cs):
    return M.revolve(cs, SEG)


# ----------------------------------------------------------------------------
# The thread
# ----------------------------------------------------------------------------
def _tooth(u):
    """How far out a tooth is (0 to 1) at u mm up one pitch: flanks 1.4 mm tall for 1.2 mm out (40 degrees from upright)."""
    u = u % PITCH
    if u < 1.4:
        return u / 1.4
    if u < 2.0:
        return 1.0
    if u < 3.4:
        return 1.0 - (u - 2.0) / 1.4
    return 0.0


def thread(r_root, z0, height, n=720):
    """A threaded post (STARTS threads side by side), its teeth standing DEPTH out from r_root, from z0 up `height`."""
    lead = PITCH * STARTS
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        r = r_root + DEPTH * _tooth(th / (2 * math.pi) * lead)
        pts.append((r * math.cos(th), r * math.sin(th)))
    sec = makers.poly(pts)
    return sec.extrude(height, n_divisions=max(8, int(height / 0.2)), twist_degrees=360.0 * height / lead).translate((0, 0, z0))


def _cone(r0, z0, r1, z1):
    return M.cylinder(z1 - z0, r0, r1, SEG).translate((0, 0, z0))


def lid_and_base(R, a, b, z_cut, lid="screw", fit=0.15):
    """The dough lid and the base, as they sit (the donut's middle at z = 0)."""
    lid2d, base2d, rs, gap = sections(R, a, b, z_cut, lid, fit)
    top, bottom = _turn(lid2d), _turn(base2d)
    if lid == "screw":
        teeth = thread(rs, -HTH, HTH) - M.cylinder(HTH + 2, rs - 0.3, rs - 0.3, SEG).translate((0, 0, -HTH - 1))
        cut = thread(rs + gap, -HTH - 0.01, HTH + DEPTH + gap + 0.5)
    else:
        teeth = M.cylinder(HTH, rs + DEPTH, rs + DEPTH, SEG).translate((0, 0, -HTH)) \
            - M.cylinder(HTH + 2, rs - 0.3, rs - 0.3, SEG).translate((0, 0, -HTH - 1))
        cut = M.cylinder(HTH + DEPTH + gap + 0.5, rs + DEPTH + gap, rs + DEPTH + gap, SEG).translate((0, 0, -HTH - 0.01))
    teeth = teeth ^ _cone(rs - 0.5, -HTH, rs + HTH + DEPTH, DEPTH)          # a 45-degree lead-in at the bottom
    top = top + teeth
    # the base's thread (or the room for the skirt): straight up to the top of the teeth, then closing in at 45 degrees
    room = _cone(rs + gap + DEPTH, 0.0, rs + gap - 0.5, DEPTH + gap + 0.5) + M.cylinder(HTH + 0.01, 400, 400, SEG).translate((0, 0, -HTH - 0.01))
    bottom = bottom - (cut ^ room)
    return top, bottom


# ----------------------------------------------------------------------------
# The icing and the sprinkles
# ----------------------------------------------------------------------------
def seam_height(R, a, b, rs, fit):
    """How high the seam is where it shows on the outside: the tube's surface meets the 45-degree cone the lid and base
    part along (r = rs + z, with the printer's fit on the base's side)."""
    lo, hi = 0.0, math.pi / 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if R + a * math.cos(mid) - (rs + fit * math.sqrt(2)) - b * math.sin(mid) > 0:
            lo = mid
        else:
            hi = mid
    return b * math.sin((lo + hi) / 2)


def icing_edges(R, a, b, seam, seed=7):
    """Where the icing stops, all the way round (360 values, one a degree): (phi on the outside, phi on the hole side),
    phi going round the tube from its outside (0) over the top (90 degrees) to the hole side (180). `seam` is how high
    the seam is on the outside. The outside edge has rounded drips: most short and wide, about one in three long and
    narrow; none comes within 2 mm of the seam."""
    rng = random.Random(seed)
    th = np.radians(np.arange(360))
    z_low = seam + 2.0                                         # the lowest any drip may reach
    z_edge = max(z_low + 2.0, 0.5 * b + 0.3 * seam)            # the icing's edge between drips
    drop = np.zeros(360)
    k = 0.0
    while k < 360:
        if rng.random() < 0.32:                                # a long, narrow drip with a round end
            width, length, p = rng.uniform(7, 11), (z_edge - z_low) * rng.uniform(0.85, 1.0), 2.6
        else:                                                  # a short, wide scallop
            width, length, p = rng.uniform(12, 22), (z_edge - z_low) * rng.uniform(0.18, 0.45), 2.0
        width = min(width, 360 - k)
        centre = k + width / 2
        x = (np.degrees(th) - centre + 180) % 360 - 180
        bump = np.clip(1 - np.abs(x / (width / 2)) ** p, 0, 1) ** (1 / p)
        drop = np.maximum(drop, length * bump)
        k += width + rng.uniform(3, 10)
    z_out = z_edge - drop
    z_out = np.convolve(np.r_[z_out[-2:], z_out, z_out[:2]], np.ones(3) / 3, mode="same")[2:-2]   # soften the corners
    phi_out = np.arcsin(np.clip(z_out / b, -1, 1))
    z_hole = 0.35 * b + 0.06 * b * np.sin(th * 5 + rng.uniform(0, 6))
    phi_hole = math.pi - np.arcsin(np.clip(z_hole / b, -1, 1))
    return phi_out, phi_hole


def _on_tube(R, a, b, phi, w):
    """A point on the tube's surface at phi (round the tube), pushed out w along its outward direction: (r, z)."""
    nr, nz = b * np.cos(phi), a * np.sin(phi)
    n = np.hypot(nr, nz)
    return R + a * np.cos(phi) + w * nr / n, b * np.sin(phi) + w * nz / n


def icing(R, a, b, phi_out, phi_hole):
    """The icing: a layer ICING thick on the top of the donut (and EMBED into it), between its two edges, with those
    edges cut back at 45 degrees. Made flat (degrees round the ring, share of the way across, depth) and bent onto the
    donut, in three overlapping pieces."""
    span = 60.0                                                # the "share across" is drawn 60 units wide, so it is refined evenly
    pieces = []
    for start in (0.0, 120.0, 240.0):
        flat = CS.square((124.0, span)).translate((start - 2.0, 0.0)).extrude(EMBED + ICING).translate((0, 0, -EMBED))
        flat = flat.refine_to_length(1.0)

        def bend(v, start=start):
            deg = v[:, 0]
            s = np.clip(v[:, 1] / span, 0, 1)
            w = v[:, 2]
            k = np.floor(deg).astype(int) % 360
            f = deg - np.floor(deg)
            lo = phi_out[k] * (1 - f) + phi_out[(k + 1) % 360] * f
            hi = phi_hole[k] * (1 - f) + phi_hole[(k + 1) % 360] * f
            back = np.maximum(w, 0) / max(a, b)                # the edges lean back 45 degrees as the icing stands out
            phi = lo + back + s * (hi - lo - 2 * back)
            r, z = _on_tube(R, a, b, phi, w)
            t = np.radians(deg)
            return np.column_stack([r * np.cos(t), r * np.sin(t), z])
        piece = flat.warp_batch(bend)
        if piece.volume() < 0:
            piece = M.compose([])                                # (never happens with this layout)
        pieces.append(piece)
    return M.batch_boolean(pieces, manifold3d.OpType.Add)


def sprinkles(R, a, b, phi_out, phi_hole, colours=3, seed=7):
    """Chunky rod sprinkles on the icing's flatter parts, a few mm apart, lying along the surface at random angles.
    Returns one solid per colour."""
    if colours <= 0:
        return []
    rng = random.Random(seed * 31 + 5)
    length, rad = 3.8, 0.75                                    # sunk so only the top 0.6 mm shows: nothing hangs over
    placed, bits = [], [[] for _ in range(colours)]
    tries = 0
    while tries < 6000:
        tries += 1
        deg = rng.uniform(0, 360)
        k = int(deg) % 360
        lo, hi = phi_out[k] + 0.12, phi_hole[k] - 0.12
        if hi <= lo:
            continue
        phi = rng.uniform(lo, hi)
        nr, nz = b * math.cos(phi), a * math.sin(phi)
        if nz / math.hypot(nr, nz) < 0.6:                       # only where the icing faces mostly up
            continue
        r, z = _on_tube(R, a, b, np.array([phi]), np.array([ICING - 0.15]))
        t = math.radians(deg)
        c = np.array([r[0] * math.cos(t), r[0] * math.sin(t), z[0]])
        if any(np.linalg.norm(c - p) < 4.4 for p in placed):
            continue
        placed.append(c)
        n = np.array([nr * math.cos(t), nr * math.sin(t), nz]) / math.hypot(nr, nz)
        e1 = np.array([-math.sin(t), math.cos(t), 0.0])        # along the ring
        e2 = np.cross(n, e1)                                    # across it, along the surface
        ang = rng.uniform(0, math.pi)
        d = (math.cos(ang) * e1 + math.sin(ang) * e2) * (length / 2 - rad)
        rod = M.batch_hull([M.sphere(rad, 12).translate(tuple(c + d)), M.sphere(rad, 12).translate(tuple(c - d))])
        bits[len(placed) % colours].append(rod)
    return [M.batch_boolean(b_, manifold3d.OpType.Add) if b_ else M() for b_ in bits]


# ----------------------------------------------------------------------------
# The maker
# ----------------------------------------------------------------------------
def donut_parts(s):
    """Every part of the donut box as it sits, the donut's middle at z = 0: {"base", "lid", "icing", "sprinkles": [...]},
    and its sizes (R, a, b, z_cut)."""
    R, a, b, z_cut = donut_size(float(s["across"]), float(s["hole"]), float(s["height"]))
    lid, base = lid_and_base(R, a, b, z_cut, s["lid"], _fit())
    rs = R + a - WALL - RING - DEPTH - (_fit() + (0.25 if s["lid"] == "screw" else 0.15))
    seam = seam_height(R, a, b, rs, _fit())                    # how high the seam shows outside
    phi_out, phi_hole = icing_edges(R, a, b, seam, int(s["seed"]))
    ice = icing(R, a, b, phi_out, phi_hole)
    n = {"none": 0, "one": 1, "three": 3}[s["sprinkles"]]
    dots = sprinkles(R, a, b, phi_out, phi_hole, n, int(s["seed"]))
    for d in dots:
        ice = ice - d
    lid = lid - ice - (M.batch_boolean(dots, manifold3d.OpType.Add) if dots else M())
    lid, ice = _no_crumbs(lid), _no_crumbs(ice)
    return {"base": base, "lid": lid, "icing": ice, "sprinkles": dots}, (R, a, b, z_cut)


def _no_crumbs(solid, smallest=0.5):
    """Drop the specks with no size to speak of that cutting one colour out of another leaves behind."""
    return M.batch_boolean([p for p in solid.decompose() if p.volume() > smallest], manifold3d.OpType.Add)


def _own_colours():
    """Until the box has its own line in palettes.json: Little Sprouts, oat dough, coral icing, butter, sky and mint
    sprinkles (the brief's colours)."""
    from . import palettes
    pal = palettes.colours("little_sprouts")
    out = list(pal)
    for slot, k in {1: 0, 2: 2, 3: 5, 4: 7, 5: 4}.items():
        out[slot - 1] = pal[k]
    return out


SPRINKLES = {"three": "Three colours", "one": "One colour", "none": "None"}
LIDS = {"screw": "Screws on (under one turn)", "lift": "Lifts off"}


def food_box(s, output, folder=None, bed=None):
    made = Made()
    across, hole, height = float(s["across"]), float(s["hole"]), float(s["height"])
    parts, (R, a, b, z_cut) = donut_parts(s)
    lift = -z_cut                                              # the base stands on its flat bottom
    slots = [s["sprinkle_slot"], s["sprinkle2_slot"], s["sprinkle3_slot"]]
    # as it prints: both parts standing as they are used, side by side (on two plates when they don't fit on one)
    from . import project
    bed = bed or (256.0, 256.0, 256.0)
    base = [(s["dough_slot"], parts["base"].translate((0, 0, lift)), "base")]
    up = HTH                                                   # the lid stands on its skirt and the hole's edge
    lid = [(s["dough_slot"], parts["lid"].translate((0, 0, up)), "lid"),
           (s["icing_slot"], parts["icing"].translate((0, 0, up)), "icing")]
    for k, d in enumerate(parts["sprinkles"]):
        if not d.is_empty():
            lid.append((slots[k], d.translate((0, 0, up)), "sprinkles" if k == 0 else f"sprinkles {k + 1}"))
    items = [{"id": "Base", "solids": [sol for _, sol, _ in base], "qty": 1, "colored": [(sl, sol) for sl, sol, _ in base]},
             {"id": "Lid", "solids": [sol for _, sol, _ in lid], "qty": 1, "colored": [(sl, sol) for sl, sol, _ in lid]}]
    names = {"Base": [n for _, _, n in base], "Lid": [n for _, _, n in lid]}
    packed = project.pack(items, bed)
    made.plates = []
    for k, pl in enumerate(packed):
        objs = [{"name": c["name"], "parts": [(slot, sol, n) for (slot, sol), n in zip(c["colored"], names[c["name"]])]}
                for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    # the picture: the lid on the base
    made.preview = [(s["dough_slot"], parts["base"].translate((0, 0, lift)), "base"),
                    (s["dough_slot"], parts["lid"].translate((0, 0, lift)), "lid"),
                    (s["icing_slot"], parts["icing"].translate((0, 0, lift)), "icing")]
    for k, d in enumerate(parts["sprinkles"]):
        if not d.is_empty():
            made.preview.append((slots[k], d.translate((0, 0, lift)), "sprinkles"))
    # (no made.view: the usual slightly-above view shows the hole and the icing best)
    if "palette" not in s:
        made.palette = _own_colours()
    if any(p.get("too_big") for p in packed):
        made.warnings.append(f"The donut is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make it smaller.")
    elif made.plates:
        made.notes.append("The base and the lid don't fit on your printer side by side, so they are on two plates: print "
                          "them one after the other.")
    if hole > across - 40:
        made.warnings.append("The hole is big for a donut this size, so there is little room inside. Make the hole smaller.")
    inside = cavity(R, a, b, z_cut + FLOOR).area() * 2 * math.pi * R / 1000.0
    made.notes.append(f"A donut box {across:.0f} mm across and {height:.0f} mm tall, with room for about {inside:.0f} ml inside "
                      "(rings, earrings, sweets in a wrapper, tokens).")
    made.notes.append("Print the base and the lid standing up, as they are used, with no supports: the lid stands on its "
                      "edge round the hole and on its skirt. Three walls and fine layers (0.16 mm) make the thread smooth.")
    if s["lid"] == "screw":
        made.notes.append("The lid screws on: two threads side by side, so it opens in under one turn. It stops when the lid "
                          "meets the base. If it is stiff, screw it on and off a few times.")
    else:
        made.notes.append("The lid lifts off: its skirt slides into the base with the printer's fit and a little more.")
    made.notes.append("The icing and sprinkles print in their own colours on top of the lid (a multi-colour printer). On "
                      "one colour they still show as raised shapes.")
    made.notes.append("It is for trinkets, not food: printed plastic isn't food-safe.")
    return made


TEMPLATES = {
    "food_box": {
        "title": "Food trinket box: donut", "group": GROUP, "outputs": ["3d"], "build": food_box,
        "about": "A trinket box shaped like a ring donut: the iced top with drips and sprinkles is the lid, the dough the "
                 "base. The lid screws on or lifts off; both print with no supports.",
        "fields": [MM("across", "Size across", 90, 64, 160), MM("hole", "The hole in the middle", 26, 14, 60),
                   MM("height", "Height", 32, 26, 70),
                   CHOICE("lid", "The lid", "screw", LIDS),
                   CHOICE("sprinkles", "Sprinkles", "three", SPRINKLES),
                   F("seed", "Drips and sprinkles (try another number to move them)", "number", 7, min=1, max=999, step=1),
                   SLOT("dough_slot", "Dough colour", 1), SLOT("icing_slot", "Icing colour", 2),
                   when(SLOT("sprinkle_slot", "Sprinkles colour", 3), sprinkles=["one", "three"]),
                   when(SLOT("sprinkle2_slot", "Second sprinkles colour", 4), sprinkles=["three"]),
                   when(SLOT("sprinkle3_slot", "Third sprinkles colour", 5), sprinkles=["three"])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
