"""Cake stands (the owner's ask, 10 December 2026): a cake stand or a two or three tier cupcake stand that comes apart for
the cupboard, the cake topper's matching partner.

  foot      a pedestal foot standing on the table, its edge in the stand's edge style, a threaded socket in its top
  plates    round plates, smaller going up, with the edge style (scallops, a pearl rim of beads, petals, or plain). Each
            prints upside down: its flat top on the bed (smooth, no supports), a rim and ribs underneath for strength
            (they grow straight up as it prints) and a hub in the middle with a plain hole through it
  columns   baluster columns between the tiers: a threaded socket in one end and a screw on the other. A column's screw
            goes down through the plate's hole into the socket below and clamps the plate between them
  top       a heart loop or a round loop handle on the top plate, or a flush cap (a single cake stand always has the cap,
            so the cake sits flat): its screw goes down through the plate into the socket below, its cone sits in the
            plate's countersink
  words     optional words inlaid flush along the front of the base plate's edge in a second colour

One thread for every join (24 mm, 4 mm pitch, flanks at 41 degrees: prints standing up). The play in the threads and the
holes comes from the printer's push fit and never scales with the stand. The brief and ChatGPT's target picture:
research/cake-stand-art-direction.md, look/_cake_stand_target.png. Research: research/cake-stand-research.md.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, FONT, MM, TEXT, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Ornaments, tags and gifts"     # (beside the party glasses; the cake topper is in "Names and text")

# the one thread (mm): never scaled
THREAD_R, PITCH, DEPTH = 12.0, 4.0, 1.2
ENG = 12.0                 # how far a screw goes into the socket below (three turns)
SOCK = 15.0                # how deep each socket is (3 mm spare below the screw's tip)
HUB_R, HUB_H = 30.0, 16.0  # the hub under each plate: as wide as the columns' ends; the plate is this thick at its middle
RIM_W, RIB_W = 5.0, 4.5    # the rim under the plate's edge, the ribs from the hub to the rim
CS_R = 20.0                # the countersink in the top plate for the cap's or handle's cone
WAIST = 19.0               # the columns' narrowest
INLAY = 0.8                # the words go this deep into the plate (four 0.2 mm layers)
STEP = 0.78                # each tier is this much of the one below
SLOTS = {"plates": 1, "columns": 2, "words": 3, "top": 4, "food": 8}

TIERS = {"1": "One plate (a cake stand)", "2": "Two tiers", "3": "Three tiers (cupcakes and treats)"}
EDGES = {"scallops": "Scallops", "beads": "A pearl rim (round beads)", "petals": "Flower petals", "plain": "Plain round"}
TOPS = {"heart": "A heart handle", "loop": "A round loop handle", "flat": "Flat (a cap, so a small cake fits on top)"}


# ----------------------------------------------------------------------------
# The thread
# ----------------------------------------------------------------------------
def thread_section(r_maj, n=120):
    """The thread's cross-section: going once round is going up one pitch. A flat crest and root, and flanks that lean
    41 degrees (1.2 mm in over 1.4 mm up), so it prints standing up either way and turns easily when a little rough."""
    r_min = r_maj - DEPTH
    pts = []
    for k in range(n):
        f = k / n
        if f < 0.15:
            r = r_maj
        elif f < 0.5:
            r = r_maj - DEPTH * (f - 0.15) / 0.35
        elif f < 0.65:
            r = r_min
        else:
            r = r_min + DEPTH * (f - 0.65) / 0.35
        th = 2 * math.pi * f
        pts.append((r * math.cos(th), r * math.sin(th)))
    return makers.poly(pts)


def threaded(length, r_maj):
    turns = length / PITCH
    return thread_section(r_maj).extrude(length, n_divisions=max(8, int(turns * 24)), twist_degrees=360.0 * turns)


def screw(length, tip_up=True):
    """A threaded screw `length` long from z = 0, its blunt tip at the top (or at the bottom, for a part that prints
    standing on its tip): the tip is cut back gently enough to print either way."""
    th = threaded(length, THREAD_R)
    c = 2.4
    prof = [(0.0, 0.0), (THREAD_R + 1, 0.0), (THREAD_R + 1, length - c), (THREAD_R - 1.6, length), (0.0, length)]
    env = M.revolve(CS([prof]), 96)
    if not tip_up:
        env = env.mirror((0, 0, 1)).translate((0, 0, length))
    return th ^ env


def socket_cut(depth, gap, roof=True):
    """The shape to cut a threaded socket `depth` deep from z = 0 upwards, with an easy start at its mouth, and a 45
    degree point for its roof when it is printed mouth-down."""
    r = THREAD_R + gap
    cut = threaded(depth + PITCH, r).translate((0, 0, -PITCH / 2)) ^ M.cylinder(depth + 1, r + 1, r + 1, 64).translate((0, 0, -1))
    cut = cut + M.cylinder(1.4, r + 0.8, r - DEPTH, 96).translate((0, 0, -0.01))
    if roof:
        cut = cut + M.cylinder(r * 1.1, r, 0.0, 96).translate((0, 0, depth - 0.01))
    return cut


# ----------------------------------------------------------------------------
# The edges
# ----------------------------------------------------------------------------
def _lobes(r, n, k, close):
    """A round outline of radius `r` made of `n` round lobes (each k times half its share of the edge)."""
    rs = k * math.pi * r / n
    rc = r - rs
    parts = [CS.circle(rc + 0.2, 180)]
    for i in range(n):
        a = 2 * math.pi * i / n + math.pi / 2
        parts.append(CS.circle(rs, 48).translate((rc * math.cos(a), rc * math.sin(a))))
    return makers.union(*parts).offset(close, ROUND, circular_segments=24).offset(-close, ROUND, circular_segments=24)


def edge_outline(style, d):
    """The plan of a plate or the foot `d` mm across in an edge style."""
    r = d / 2
    if style == "scallops":
        return _lobes(r, max(9, round(2 * math.pi * r / 36)), 1.28, 2.0)
    if style == "petals":
        return _lobes(r, max(7, round(2 * math.pi * r / 58)), 1.18, 2.5)
    if style == "beads":                                    # fused round pearls, each 10 mm (no fragile strings)
        b = 5.0
        n = int(2 * math.pi * (r - b) / (2 * b * 0.94))
        return _lobes(r, n, b * n / (math.pi * r), 0.5)
    return CS.circle(r, 240)


def inner_radius(cs):
    """How far in the edge's deepest dip is."""
    pts = np.vstack([np.asarray(p) for p in cs.to_polygons()])
    return float(np.min(np.hypot(pts[:, 0], pts[:, 1])))


def chamfered(cs, height, c=0.8, soft=1.5):
    """A flat shape `height` tall, standing on a small 45 degree chamfer at the bed and rounded over at the top."""
    k = 4
    base = makers.union_solids([extrude(cs.offset(-(c - c * i / k), ROUND), c / k + 0.01, c * i / k) for i in range(k)])
    return base + makers.soft_extrude(cs, height - c, c, soft)


# ----------------------------------------------------------------------------
# The parts (each made the way up it prints)
# ----------------------------------------------------------------------------
def plate(d, style, hole_gap, countersink=False, words=None):
    """A plate upside down: its top (where the food goes) on the bed at z = 0. Returns (plate, inlaid words or None)."""
    R = d / 2
    slab, rim_h = plate_t(d)
    out = edge_outline(style, d)
    body = chamfered(out, slab + 0.01, soft=0.0)
    ring = out - out.offset(-RIM_W, ROUND)
    body = body + makers.soft_extrude(ring, rim_h - slab + 0.01, slab - 0.01, 1.5)
    body = body + makers.soft_extrude(CS.circle(HUB_R, 128), HUB_H - slab + 0.01, slab - 0.01, 1.5)
    x0, x1 = HUB_R - 1.0, R - 1.0
    n = 8 if d > 170 else 6
    rib_cs = makers.poly([(x0, slab - 0.01), (x1, slab - 0.01), (x1, rim_h - 0.5), (x0, HUB_H - 0.5)])
    rib = extrude(rib_cs, RIB_W).rotate((90, 0, 0)).translate((0, RIB_W / 2, 0))
    ribs = makers.union_solids([rib.rotate((0, 0, 360.0 * k / n + 180.0 / n)) for k in range(n)])
    body = body + (ribs ^ extrude(out.offset(-1.5, ROUND), HUB_H))
    rh = THREAD_R + hole_gap
    body = body - M.cylinder(HUB_H + 2, rh, rh, 96).translate((0, 0, -1))
    if countersink:
        body = body - M.cylinder(cs_depth(hole_gap) + 0.01, CS_R, rh, 96).translate((0, 0, -0.01))
    inlay = None
    if words is not None and not words.is_empty():
        inlay = extrude(words, INLAY)
        body = body - inlay
    return body, inlay


def plate_t(d):
    """How thick a plate `d` mm across is: (its floor, at its rim)."""
    slab = 5.0 if d < 190 else 6.0
    return slab, slab + 4.5


def cs_depth(hole_gap):
    """How deep the countersink is: steeper than 45 degrees (it prints upside down, its slope is a ceiling)."""
    return (CS_R - THREAD_R - hole_gap) * 1.15


def foot(d, H, style, gap):
    """The pedestal foot standing as it prints: an edged base, a flared neck up to the columns' width, a bead ring under
    a collar, and a threaded socket in its flat top."""
    base_t = 9.0
    base = chamfered(edge_outline(style, d), base_t, soft=2.5)
    rb = d / 2 - 17.0                                   # (a broad bell, a step in from the edge)
    z0, z1 = base_t - 0.5, H - 6.0
    prof = [(0.0, z0)]
    for t in np.linspace(0, 1, 24):
        prof.append((HUB_R + (rb - HUB_R) * (1 - t) ** 2.2, z0 + (z1 - z0) * t))
    if H >= 50:                                             # (a bead ring under the collar: in and out at 41 degrees)
        prof = [p for p in prof if p[1] < z1 - 8.0]
        zb = z1 - 8.0
        prof += [(HUB_R, zb), (HUB_R + 3.0, zb + 3.5), (HUB_R, zb + 7.0), (HUB_R, z1)]
    for t in np.linspace(0, math.pi / 2, 6):
        prof.append((HUB_R - 1.5 + 1.5 * math.cos(t), H - 1.5 + 1.5 * math.sin(t)))
    prof.append((0.0, H))
    neck = M.revolve(CS([prof]), 128)
    sock = socket_cut(SOCK, gap, roof=False).rotate((180, 0, 0)).translate((0, 0, H))
    return base + neck - sock


def column(L, gap):
    """A column upside down as it prints: the socket end on the bed, the baluster narrowing to its waist (a bead ring
    halfway) and widening back no steeper than 41 degrees, then the shoulder and the screw on top."""
    prof = [(0.0, 0.0), (HUB_R - 0.8, 0.0), (HUB_R, 0.8), (HUB_R, 7.0)]
    h1, h2 = 16.0, 22.0
    span = HUB_R - WAIST
    for t in np.linspace(0, 1, 13)[1:]:
        prof.append((WAIST + span * (1 + math.cos(math.pi * t)) / 2, 7.0 + h1 * t))
    za, zb = 7.0 + h1, L - 7.0 - h2
    if zb - za > 14:
        zm = (za + zb) / 2
        prof += [(WAIST, zm - 4.5), (WAIST + 4.0, zm + 0.5), (WAIST, zm + 4.5)]
    prof.append((WAIST, zb))
    for t in np.linspace(0, 1, 13)[1:]:
        prof.append((WAIST + span * (1 - math.cos(math.pi * t)) / 2, zb + h2 * t))
    prof.append((HUB_R, L - 1.5))
    for t in np.linspace(0, math.pi / 2, 6)[1:]:
        prof.append((HUB_R - 1.5 + 1.5 * math.cos(t), L - 1.5 + 1.5 * math.sin(t)))
    prof.append((0.0, L))
    body = M.revolve(CS([prof]), 128)
    return body + screw(HUB_H + ENG).translate((0, 0, L - 0.01)) - socket_cut(SOCK, gap)


def _hull(*shapes):
    return CS.batch_hull(list(shapes))


def _v_to(c, rc, rs, lean=38.0):
    """How high a lobe of radius rc, `c` mm out from the middle, must sit above a small round of radius rs at the bottom
    so the line joining them leans no more than `lean` degrees from upright."""
    lo, hi = rs + 1.0, 400.0
    for _ in range(60):
        z = (lo + hi) / 2
        L = math.hypot(c, z - rs)
        ang = math.degrees(math.atan2(c, z - rs) + math.asin(min(1.0, (rc - rs) / L)))
        lo, hi = (z, hi) if ang > lean else (lo, z)
    return hi


def handle_shape(kind):
    """The handle's outline in its own (x, up) plane, its bottom at (0, 0): a heart loop or a round loop. Every edge that
    faces down leans 38 degrees or less from upright, and each opening has a pointed roof, so it prints standing."""
    W, rs = 8.5, 6.0
    if kind == "heart":
        rc, cx = 19.0, 16.0
        zc = _v_to(cx, rc, rs)
        out = makers.union(*[_hull(CS.circle(rc, 96).translate((sx * cx, zc)), CS.circle(rs, 48).translate((0, rs))) for sx in (-1, 1)])
        ri = rc - W
        tip = CS.circle(0.3, 12)
        zci = zc
        bot = CS.circle(1.5, 24).translate((0, rs + W * 1.9))
        hole = makers.union(*[_hull(CS.circle(ri, 64).translate((sx * cx, zci)), tip.translate((sx * cx, zci + ri * 1.42)), bot)
                              for sx in (-1, 1)])
        return out - hole
    ro = 24.0
    zc = _v_to(0.0, ro, rs)
    out = _hull(CS.circle(ro, 96).translate((0, zc)), CS.circle(rs, 48).translate((0, rs)))
    ri = ro - W - 1.0
    hole = _hull(CS.circle(ri, 64).translate((0, zc)), CS.circle(0.3, 12).translate((0, zc + ri * 1.42)))
    return out - hole


def _slab_y(cs, T):
    """A flat outline drawn in (x, up) made into a plate `T` thick across y, its edges stepped in to look softened."""
    def one(c, t):
        return extrude(c, t).rotate((90, 0, 0)).translate((0, t / 2, 0))
    return one(cs.offset(-1.4, ROUND), T) + one(cs.offset(-0.6, ROUND), T - 1.4) + one(cs, T - 3.0)


def top_piece(kind, hole_gap):
    """What goes on top: (the part as it prints, the height of the plate's top face above its print bed, its way up:
    "up" = as it prints, "flip" = turned over). The flat cap prints on its face; a handle stands on its screw."""
    cd = cs_depth(hole_gap)
    L = HUB_H - cd + ENG
    if kind == "flat":
        cone = M.cylinder(cd, CS_R - hole_gap, THREAD_R, 96)
        part = cone + screw(L).translate((0, 0, cd - 0.01))
        part = part - M.cube((26.0, 3.0, 3.0), True).translate((0, 0, 1.49))        # (a slot for a coin to tighten it)
        return part, 0.0, "flip"
    st = screw(L, tip_up=False)
    cone = M.cylinder(cd, THREAD_R, CS_R - hole_gap, 96).translate((0, 0, L - 0.01))
    z0 = L + cd
    collar = M.cylinder(7.0, CS_R - hole_gap, 10.0, 96).translate((0, 0, z0 - 0.01))
    hand = _slab_y(handle_shape(kind), 13.0).translate((0, 0, z0 + 3.0))
    return st + cone + collar + hand, z0, "up"


# ----------------------------------------------------------------------------
# The words
# ----------------------------------------------------------------------------
def _dense(p, step=0.4):
    p = np.asarray(p, dtype=float)
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(1, int(math.ceil(np.hypot(*(b - a)) / step)))
        for t in np.arange(n) / n:
            out.append(a + (b - a) * t)
    return np.array(out)


def arc_words(text, font, letter_mm, r_base, most_turn=2.5):
    """Words bent round the front of a plate, the bottoms of the letters `r_base` from the middle, reading left to right
    from the front with their tops towards the middle. Returns (shape, letter height used) or (empty, 0) for no words."""
    from . import text2d
    text = " ".join(str(text).split())
    if not text:
        return CS(), 0.0
    cs = text2d.text_shape(text, font, letter_mm)
    if cs.is_empty():
        return CS(), 0.0
    b = cs.bounds()
    h = b[3] - b[1]
    r_mid = r_base - h / 2
    if (b[2] - b[0]) / r_mid > most_turn:                       # (too long for the front of the plate: smaller)
        k = most_turn * r_mid / (b[2] - b[0])
        return arc_words(text, font, letter_mm * k * 0.98, r_base, most_turn)
    polys = []
    for p in cs.to_polygons():
        q = _dense(p)
        th = -math.pi / 2 + q[:, 0] / r_mid
        r = r_base - (q[:, 1] - b[1])
        polys.append([(float(x), float(y)) for x, y in zip(r * np.cos(th), r * np.sin(th))])
    return CS(polys), letter_mm


# ----------------------------------------------------------------------------
# What it looks like (not printed)
# ----------------------------------------------------------------------------
def cupcake():
    case = M.cylinder(36.0, 22.0, 28.0, 48)
    dome = M.sphere(27.0, 48).scale((1.0, 1.0, 1.25)).translate((0, 0, 36.0)) ^ M.cylinder(40.0, 40, 40, 8).translate((0, 0, 36.0))
    return case + dome


def cupcake_spots(R, middle, words_r=None):
    """Where cupcakes stand on a plate of radius R (for the picture): three round a column, in front and behind a
    handle (it is thin that way), one in the middle of a flat top. Clear of the words along the front."""
    if middle == "column":
        hi = R - 25.0 if words_r is None else min(R - 25.0, words_r - 31.0)
        rr = max(HUB_R + 31.0, hi)
        return [(rr * math.cos(math.radians(a)), rr * math.sin(math.radians(a))) for a in (-90, 30, 150)]
    if middle == "handle":
        rr = min(R - 25.0, max(6.5 + 31.0, CS_R + 24.0))
        return [(0.0, -rr), (0.0, rr)]
    return [(0.0, 0.0)]


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def sizes(s):
    tiers = int(s["tiers"])
    d0 = float(s["plate_mm"])
    return [max(120.0, d0 * STEP ** k) for k in range(tiers)]


def cake_stand(s, output, folder=None, bed=None):
    from . import calibrate, project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    gap = max(0.25, fit + 0.15)                                   # thread play a side: your push fit plus a little
    hole_gap = max(0.4, fit + 0.25)                               # round the screws where they pass through a plate
    tiers = int(s["tiers"])
    ds = sizes(s)
    style = s["edge"]
    top = "flat" if tiers == 1 else s["top"]
    H = float(s["foot_h"])
    G = float(s["gap_mm"])
    foot_d = max(110.0, ds[0] * (0.6 if tiers == 1 else 0.56))

    # the words, along the front of the base plate
    words_use = CS()
    if s["words"]:
        r_in = inner_radius(edge_outline(style, ds[0]))
        r_base = r_in - 5.0
        want = float(s["words_mm"])
        words_use, used = arc_words(s["text"], s["font"], want, r_base)
        if tiers == 1 and not words_use.is_empty():              # (on a cake stand they must stay outside the cake board)
            need = float(s["cake_mm"]) / 2 + 2.0
            for _ in range(3):
                reach = min(math.hypot(x, y) for p in words_use.to_polygons() for x, y in p)
                if reach >= need - 0.05:
                    break
                k = (r_base - need) / max(r_base - reach, 1e-6)
                if k <= 0.05:
                    words_use = CS()
                    break
                words_use, used = arc_words(s["text"], s["font"], used * k * 0.98, r_base)
        if words_use.is_empty():
            made.warnings.append("There is no room for the words: type them, make the plate bigger (or the cake board smaller), "
                                 "or untick the words." if str(s["text"]).strip() else "Type the words for the plate's edge, or untick the words.")
        else:
            if used < want - 0.5:
                made.notes.append(f"The words came out {used:.0f} mm tall (not {want:g}) to fit round the front"
                                  + (" outside the cake board." if tiers == 1 else "."))
            if used < 7.0:
                made.warnings.append(f"The words are only {used:.0f} mm tall: use fewer words, a bigger plate"
                                     + (" or a smaller cake board." if tiers == 1 else "."))

    # the parts as they print
    plates = []
    for k, d in enumerate(ds):
        last = k == tiers - 1
        w = words_use.mirror((0.0, 1.0)) if k == 0 and not words_use.is_empty() else None   # (it prints upside down)
        plates.append(plate(d, style, hole_gap, countersink=last, words=w))
    ft = foot(foot_d, H, style, gap)
    lens = [G - HUB_H + plate_t(d)[1] for d in ds[1:]]          # (the room under the rim of the plate above is G)
    cols = [column(L, gap) for L in lens]
    tp, tp_face, tp_way = top_piece(top, hole_gap)

    items = [{"id": "Foot", "solids": [ft], "qty": 1, "colored": [(SLOTS["columns"], ft)]}]
    names = ["Base plate", "Middle plate", "Top plate"] if tiers == 3 else (["Base plate", "Top plate"] if tiers == 2 else ["Plate"])
    for name, (pl, inlay) in zip(names, plates):
        colored = [(SLOTS["plates"], pl)] + ([(SLOTS["words"], inlay)] if inlay is not None else [])
        items.append({"id": name, "solids": [pl] + ([inlay] if inlay is not None else []), "qty": 1, "colored": colored})
    for k, (L, col) in enumerate(zip(lens, cols)):
        same = [j for j, L2 in enumerate(lens) if abs(L2 - L) < 0.01]
        if same[0] == k:
            label = "Column" if len(set(round(x, 2) for x in lens)) == 1 else f"Column ({L + HUB_H + ENG:.0f} mm)"
            items.append({"id": label, "solids": [col], "qty": len(same), "colored": [(SLOTS["columns"], col)]})
    top_name = {"flat": "Top cap", "heart": "Heart handle", "loop": "Loop handle"}[top]
    items.append({"id": top_name, "solids": [tp], "qty": 1, "colored": [(SLOTS["top"], tp)]})

    # put together, for the picture: everything on the middle line, so a screw turned into its socket moves nothing else
    shown = [(SLOTS["columns"], ft, "Foot")]
    face = H + HUB_H                                              # the base plate's top face
    faces = []
    for k, (pl, inlay) in enumerate(plates):
        flip = lambda m, f=face: m.rotate((180, 0, 0)).translate((0, 0, f))    # noqa: E731
        shown.append((SLOTS["plates"], flip(pl), names[k]))
        if inlay is not None:
            shown.append((SLOTS["words"], flip(inlay), "Words"))
        faces.append(face)
        if k < tiers - 1:
            Lc = lens[k]
            c = cols[k].rotate((180, 0, 0)).translate((0, 0, face + Lc))
            shown.append((SLOTS["columns"], c, "Column"))
            face = face + Lc + HUB_H
    if tp_way == "flip":
        t = tp.rotate((180, 0, 0)).translate((0, 0, face))
    else:
        t = tp.translate((0, 0, face - tp_face))
    shown.append((SLOTS["top"], t, top_name))
    shown = _screwed_in(shown)

    # the food (not printed): a cake on a single stand, cupcakes on a tiered one
    if s["show_food"]:
        if tiers == 1:
            cake = makers.soft_extrude(CS.circle(float(s["cake_mm"]) / 2, 128), 1.5) + \
                makers.soft_extrude(CS.circle(float(s["cake_mm"]) / 2 - 6, 128), 90.0, 1.5, 6.0)
            shown.append((SLOTS["food"], cake.translate((0, 0, faces[0] + 0.05)), "your cake on its board (not printed)"))
        else:
            cc = cupcake()
            words_r = None if words_use.is_empty() else min(math.hypot(x, y) for p in words_use.to_polygons() for x, y in p)
            for k, f in enumerate(faces):
                middle = "column" if k < tiers - 1 else ("flat" if top == "flat" else "handle")
                for x, y in cupcake_spots(ds[k] / 2, middle, words_r if k == 0 else None):
                    shown.append((SLOTS["food"], cc.translate((x, y, f)), "a cupcake (not printed)"))

    packed = project.pack(items, bed)
    made.plates = []
    for k, pl in enumerate(packed):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    made.preview = shown
    made.view = 0.75
    if any(p.get("too_big") for p in packed):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make the plate smaller.")
    tall = bed[2] if len(bed) > 2 else 256.0
    if max([H] + [L + HUB_H + ENG for L in lens]) > tall - 2:
        made.warnings.append(f"A part is taller than your printer can print ({tall:g} mm). Make the foot or the room between tiers smaller.")

    across = ", ".join(f"{d:.0f}" for d in ds)
    made.notes.append((f"A cake stand with a {ds[0]:.0f} mm plate on a {H:g} mm foot" if tiers == 1 else
                       f"A {tiers} tier stand: plates {across} mm across, {G:g} mm between the tiers") +
                      f", {EDGES[style].lower()} on the edges. It comes apart for the cupboard.")
    made.notes.append("How it goes together: " + ("put the plate on the foot and screw the cap down through it into the foot."
                      if tiers == 1 else "put the base plate on the foot and screw a column down through it into the foot; "
                      "put the next plate on that column and screw the next column (or the top) down through it. Hand tight.")
                      + (" Tighten the cap with a coin in its slot." if top == "flat" else ""))
    made.notes.append("Print the plates upside down (their flat tops on the bed, as they come), the foot standing, the columns "
                      "upside down and the top as it comes: no supports. Use 3-4 walls and 25% infill or more, so the plates "
                      f"are stiff. The threads have {gap:.2f} mm of play a side (from your printer's push fit); if one is "
                      "stiff, run it in and out a few times.")
    if not words_use.is_empty():
        made.notes.append("The words are inlaid flush in the base plate's first layers: give them their own colour (the plate's "
                          "first 0.8 mm), so there is no ledge to catch crumbs.")
    if tiers == 1:
        made.notes.append(f"Up to a {max(0.0, inner_radius(edge_outline(style, ds[0])) * 2 - 10):.0f} mm cake board fits on the plate. "
                          "Dowel a stacked cake as you normally would; the stand holds the plate, not the cake's tiers.")
    made.notes.append("Food: always put a cake board, a paper doily or cupcake cases between the food and the plastic. Printed "
                      "layer lines can hold crumbs and germs, and this tool doesn't make anything food-safe; a filament sold as "
                      "food-safe is your choice to make.")
    made.notes.append("No hot food on PLA, and wash by hand in warm (not hot) soapy water, never the dishwasher: PLA softens at "
                      "about 55-60 C. Lift the stand by its base plate, not the handle.")
    return made


def _screwed_in(shown):
    """Each socket turned round the middle line until its thread sits round the screw above it with room all round (the
    picture must not show one running into the other). It works down from the top, so the handle keeps facing the front;
    the columns and foot are round, and everything stands on the middle line, so nothing else moves."""
    out = list(shown)
    studs = [i for i, p in enumerate(out) if p[2] in ("Column", "Top cap", "Heart handle", "Loop handle")]
    for i in reversed(studs):
        part = out[i][1]
        b = part.bounding_box()
        below = [j for j in range(i) if out[j][2] in ("Foot", "Column") and b[2] - 1 < out[j][1].bounding_box()[5] < b[2] + 60]
        if not below:
            continue
        j = below[-1]
        slot, hold, name = out[j]
        hb = hold.bounding_box()
        win = M.cylinder(SOCK + 2, THREAD_R + 3, THREAD_R + 3, 48).translate((0, 0, hb[5] - SOCK - 1))
        h_local, p_local = hold ^ win, part ^ win
        best = min(((h_local.rotate((0, 0, a)) ^ p_local).volume(), a) for a in range(0, 360, 6))
        if best[0] > 0.0:
            best = min([best] + [((h_local.rotate((0, 0, a / 2)) ^ p_local).volume(), a / 2)
                                 for a in range(2 * best[1] - 12, 2 * best[1] + 13)])
        out[j] = (slot, hold.rotate((0, 0, best[1])), name)
    return out


def _join():
    makers.TEMPLATES["cake_stand"] = {
        "title": "Cake stand", "group": GROUP, "outputs": ["3d"], "build": cake_stand,
        "about": "A cake stand, or a two or three tier stand for cupcakes, that screws together and comes apart for the cupboard. "
                 "Scalloped, beaded or petal edges to match the cake topper, a heart handle on top and your words inlaid along "
                 "the front. Every part prints with no supports.",
        "fields": [CHOICE("tiers", "How many tiers", "3", TIERS),
                   MM("plate_mm", "Base plate across", 230, 140, 236, step=1),
                   when(MM("cake_mm", "Your cake board across", 160, 100, 230, step=1), tiers=["1"]),
                   CHOICE("edge", "Edges", "scallops", EDGES),
                   when(CHOICE("top", "On top", "heart", TOPS), tiers=["2", "3"]),
                   MM("foot_h", "Foot height", 60, 30, 150, step=1),
                   when(MM("gap_mm", "Room between tiers", 110, 75, 180, step=1), tiers=["2", "3"]),
                   CHECK("words", "Words along the front of the base plate", True),
                   when(TEXT("Happy Birthday"), words=[True]),
                   when(FONT("Pacifico"), words=[True]),
                   when(MM("words_mm", "Letter height", 14, 7, 20), words=[True]),
                   CHECK("show_food", "Show it with a cake or cupcakes (not printed)", True)]}


_join()
