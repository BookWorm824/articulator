"""Play food that cuts (Reel 39, Build list 50, 10 December 2026): fruit and veg in halves (or quarters, or slices) that a
child "cuts" with a chunky play knife; the pieces hold together with magnets sealed inside.

  halves    every half prints cut face down, so the face is smooth and its picture (segments, seeds, a star of pips) is
            printed in colour in the first layers; the outside, a plain dome in one colour, grows upwards with no overhangs
  magnets   two round magnets in every cut face, at the same two spots, 1 mm under the face. The print pauses at one height
            for the whole plate (the bread's middle slices pause a second time near their top), you drop the magnets in,
            and the printer covers them over. One pocket of each pair has a little notch: the magnet from the top of the
            stack goes in it as it comes, the next one goes in the plain pocket turned over. Then every face is the same,
            so any half snaps onto any other half of that food
  set       an orange, a lemon, a kiwi, a star fruit, a watermelon slice in two quarters, a tomato, an apple (cut across,
            so the star of pips shows), a loaf (two ends and two slices) and a carrot (two pieces), with a cutting board
            and a chunky blunt knife

The magnet pockets come from your printer's push fit (calibrate.current()["fit"]), never scaled. The design brief and
ChatGPT's target picture: research/play-food-art-direction.md, look/_play_food_target.png.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, MM, Made, extrude

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Dollhouses and toys"

# colours (filament slots); the food colours are fixed, a purple orange isn't an orange
CREAM, ORANGE, YELLOW, GREEN, RED, BROWN, SEED, WOOD = 1, 2, 3, 4, 5, 6, 7, 8
PALETTE = ["#F6EAD0", "#F07A1C", "#F5CF2A", "#4FA83D", "#E2443B", "#A8703A", "#2E2320", "#DDB98A"]
NAMES = ["cream", "orange", "lemon yellow", "leaf green", "tomato red", "crust brown", "seed dark", "light wood"]

INLAY = 0.8          # how deep the cut face's colours go (4 layers of 0.2 mm)
COVER = 1.0          # plastic over each magnet, on the face side (never scaled)
WALL = 1.2           # plastic round the side of each magnet pocket, at least
CHAMFER = 0.6        # the 45 degree edge round every cut face, where it meets the bed
LAYER = 0.2

MAGNETS = {"6x3": "6 x 3 mm round magnets", "8x3": "8 x 3 mm round magnets (stronger)", "10x3": "10 x 3 mm round magnets (strongest)",
           "6x2": "6 x 2 mm round magnets (thinner)", "none": "No magnets (the pieces just sit together)"}
FOODS = {"orange": "An orange", "lemon": "A lemon", "kiwi": "A kiwi", "star_fruit": "A star fruit",
         "watermelon": "A watermelon slice", "tomato": "A tomato", "apple": "An apple", "loaf": "A loaf of bread",
         "carrot": "A carrot"}
ON_AT_START = ("orange", "lemon", "kiwi", "star_fruit", "watermelon")
BOARDS = {"board": "A cutting board", "none": "No board"}


# ----------------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------------
def loft(radius, H, n=144, rings=44, chamfer=CHAMFER):
    """A solid standing on its flat bottom (the cut face) from z = 0 up to H: at height z its outline is the closed curve
    r = radius(theta, z) round the middle. Narrowing upwards never overhangs; the bottom edge gets a 45 degree chamfer.
    Rings are packed closer near the top, where a dome turns fastest."""
    th = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    t = np.linspace(0.0, 1.0, rings)
    zs = np.unique(np.concatenate([[0.0, chamfer * 0.5, chamfer], H * np.sin(t * math.pi / 2)]))
    zs = zs[(zs >= 0) & (zs <= H)]
    rows = []
    for z in zs:
        r = np.maximum(np.asarray(radius(th, min(z, H)), dtype=float), 0.4) - max(0.0, chamfer - z)
        rows.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n, z)]))
    K = len(rows)
    verts = np.vstack([[0.0, 0.0, 0.0]] + rows + [[0.0, 0.0, zs[-1]]])
    i = np.arange(n)
    j = (i + 1) % n
    tris = [np.column_stack([np.zeros(n, int), 1 + j, 1 + i])]
    for k in range(K - 1):
        a, b = 1 + k * n + i, 1 + k * n + j
        c, d = 1 + (k + 1) * n + j, 1 + (k + 1) * n + i
        tris += [np.column_stack([a, b, c]), np.column_stack([a, c, d])]
    top = len(verts) - 1
    last = 1 + (K - 1) * n
    tris.append(np.column_stack([np.full(n, top), last + i, last + j]))
    mesh = manifold3d.Mesh(vert_properties=np.asarray(verts, dtype=np.float32), tri_verts=np.asarray(np.vstack(tris), dtype=np.uint32))
    return M(mesh)


def face_of(radius, n=144):
    """The cut face's outline (at z = 0, inside the chamfer)."""
    th = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    r = np.asarray(radius(th, 0.0), dtype=float) - CHAMFER
    return makers.poly(list(zip(r * np.cos(th), r * np.sin(th))))


def disc(r, n=96):
    return CS.circle(float(r), n)


def spokes(n, r0, r1, w, turn=0.0):
    """n straight lines from r0 out to r1, w wide, evenly round (the first at `turn` degrees from +y)."""
    bar = makers.rounded_rect(w, r1 - r0, w / 2).translate((0.0, (r0 + r1) / 2))
    return makers.union(*[bar.rotate(turn + 360.0 * k / n) for k in range(n)])


def seed(length, width):
    """A teardrop seed, its point at +y."""
    return CS.hull(CS.batch_boolean([disc(width / 2, 24), disc(0.25, 8).translate((0.0, length - width / 2))], manifold3d.OpType.Add)) \
        .translate((0.0, -(length - width) / 2))


def seeds_round(count, r, length, width, pointing_in=True, turn=0.0):
    s = seed(length, width)
    if pointing_in:
        s = s.rotate(180.0)
    return makers.union(*[s.translate((0.0, r)).rotate(turn + 360.0 * k / count) for k in range(count)])


def star_r(th, R, inner, points=5, sharp=1.6):
    """A rounded star's radius at angle th (one point straight up, +y)."""
    f = ((1 + np.cos(points * (th - math.pi / 2))) / 2) ** sharp
    return R * (inner + (1 - inner) * f)


def polar_shape(fn, n=180):
    th = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    r = fn(th)
    return makers.poly(list(zip(r * np.cos(th), r * np.sin(th))))


def shell_on(body, H, R, cs, thick=1.2, above=0.55):
    """A thin piece in another colour lying on a dome's top (a tomato's green star, an orange's button): the dome made a
    little bigger, cut to the outline `cs`, less the dome; only above `above` x its height. It rests on the dome, so it
    never hangs over nothing."""
    big = body.scale((1 + thick / R, 1 + thick / R, 1 + thick / H))
    prism = extrude(cs, H + thick + 2, H * above)
    return (big ^ prism) - body


def stem(r, z0, z1, n=32):
    """A short round stem standing up, its top softly rounded."""
    return makers.soft_extrude(disc(r, n), z1 - z0, z0, soft=min(r * 0.8, 1.6))


def disjoint(regions, within):
    """[(slot, outline)] made not to overlap, in 2D, inside `within` (later ones win where they overlap)."""
    out, taken = [], CS()
    for slot, cs in reversed(list(regions)):
        cs = (cs ^ within) - taken
        if cs.area() > 0.05:
            out.append((slot, cs))
            taken = taken + cs
    return out[::-1]


def tidy(sol):
    """Drop slivers with no volume that cutting colours apart leaves behind. (Used before the magnet pockets are cut, so
    there are no sealed hollows to lose.)"""
    bits = sol.decompose()
    keep = [b for b in bits if b.volume() > 0.05]
    if len(keep) == len(bits):
        return sol
    return M.batch_boolean(keep, manifold3d.OpType.Add) if keep else M()


# ----------------------------------------------------------------------------
# Magnets
# ----------------------------------------------------------------------------
def magnet_size(choice):
    if choice == "none":
        return None
    d, h = choice.split("x")
    return float(d), float(h)


class Magnets:
    """Two pockets per cut face, mirrored across the face's up-down line (x = 0), so any face fits any other. The pocket at
    -x has a notch: the magnet off the top of the stack goes in it as it comes; the other is turned over."""

    def __init__(self, choice, fit):
        self.size = magnet_size(choice)
        if self.size:
            d, h = self.size
            self.d = d + 2 * (fit + 0.05)                              # a drop-in fit a side: your push fit plus a little
            self.deep = math.ceil((h + 0.2) / LAYER - 1e-6) * LAYER    # (its top on a whole layer, where the print pauses)
            self.notch = 1.1

    def __bool__(self):
        return self.size is not None

    def low(self):
        """The pause height for pockets just above a face lying on the bed."""
        return COVER + self.deep

    def pocket(self, x, y, notched, z0):
        p = M.cylinder(self.deep, self.d / 2, self.d / 2, 48).translate((x, y, z0))
        if notched:
            p = p + M.cylinder(self.deep, self.notch, self.notch, 16).translate((x, y + self.d / 2, z0))
        return p

    def pockets(self, px, py, top=None):
        """Both pockets: just above the bed (top=None), or just under a top face at height `top`."""
        z0 = COVER if top is None else top - COVER - self.deep
        return self.pocket(-px, py, True, z0) + self.pocket(px, py, False, z0)

    def spread(self, R, py=0.0, least_wall=2.0):
        """How far from the middle the two pockets go for a face about R across (half its width at that height)."""
        return max(self.d / 2 + least_wall / 2, 0.42 * R)


# ----------------------------------------------------------------------------
# One piece = a body, the colours set into its cut face, and its magnet pockets
# ----------------------------------------------------------------------------
def piece(name, body, body_slot, face, regions, mags, spots, extra=(), top_face=None):
    """Put a piece together. `face` is the cut face's outline on the bed; `regions` [(slot, outline)] are its colours
    (later ones over earlier ones); `spots` (px, py) where its magnets go; `extra` [(slot, solid)] are other-colour parts
    standing on the body (a stem, leaves); `top_face` the height of a second cut face at the top (a middle slice).
    Returns {"name", "parts": [(slot, solid, name)], "spots"}."""
    parts = []
    regs = disjoint(regions, face.offset(-0.02, ROUND))
    for slot, cs in regs:
        parts.append((slot, extrude(cs, INLAY), name))
    taken = extrude(CS.batch_boolean([cs for _, cs in regs], manifold3d.OpType.Add), INLAY) if regs else M()
    holes = M()
    if mags:
        holes = mags.pockets(*spots)
        if top_face is not None:
            holes = holes + mags.pockets(*spots, top=top_face)
    main = tidy(body - taken) - holes
    parts.insert(0, (body_slot, main, name))
    solid = body
    for slot, sol in extra:                                            # (each extra less the body and the extras before it)
        sol = tidy(sol - solid)
        solid = solid + sol
        parts.append((slot, sol - holes, name))
    return {"name": name, "parts": [p for p in parts if not p[1].is_empty()], "spots": spots, "top": top_face}


def round_half(name, radius, H, slot, regions, mags, spots=None, extra=()):
    body = loft(radius, H)
    face = face_of(radius)
    R = float(np.mean(radius(np.linspace(0, 2 * math.pi, 36, endpoint=False), 0.0)))
    if spots is None:
        spots = (mags.spread(R) if mags else 0.4 * R, 0.0)
    extra = [(s, f(body)) if callable(f) else (s, f) for s, f in extra]
    return piece(name, body, slot, face, regions, mags, spots, extra)


def citrus_face(R, peel, pith, segs, centre, line_w, turn=0.0):
    """Segments: the peel (the body's colour) round the edge, a pale pith ring, pale lines and a pale middle."""
    r_seg = R - peel - pith
    lines = spokes(segs, 0.0, r_seg + 0.5, line_w, turn)
    flesh = (disc(r_seg) - disc(centre) - lines).offset(-0.9, ROUND).offset(0.9, ROUND)
    return disc(R - peel) - flesh


# ----------------------------------------------------------------------------
# The foods (k = size / 70: everything but the magnets and gaps follows the size)
# ----------------------------------------------------------------------------
def orange(k, mags):
    R, H = 35.0 * k, 31.0 * k
    rad = lambda th, z: R * np.sqrt(np.clip(1 - (z / H) ** 2, 0.0, 1.0)) ** 0.9 + 0 * th     # noqa: E731
    face = citrus_face(R - CHAMFER, 1.8, 4.0 * k, 10, 4.4 * k, 1.8)
    button = polar_shape(lambda th: star_r(th, 5.5 * k, 0.55))
    h = round_half("Orange half", rad, H, ORANGE, [(CREAM, face)], mags, extra=[(GREEN, lambda b: shell_on(b, H, R, button, 1.0, 0.8))])
    return [(h, 2)]


def lemon(k, mags):
    R, H, rn = 29.0 * k, 37.0 * k, 5.5 * k
    Hd = 31.0 * k

    def rad(th, z):
        dome = R * np.clip(1 - (z / Hd) ** 2, 0.0, 1.0) ** 0.55
        nub = rn * np.clip(1 - ((z - (H - 2.5 * k)) / (2.5 * k)) ** 2, 0.15, 1.0) ** 0.5 if z > H - 2.5 * k else rn
        oval = 1.0 / np.sqrt((np.cos(th) / 1.06) ** 2 + (np.sin(th) / 0.946) ** 2)    # (1.12 : 1, long across x)
        return np.maximum(dome * oval, nub)
    face = citrus_face(R - CHAMFER, 1.6, 3.2 * k, 9, 3.4 * k, 1.6).scale((1.06, 0.946))
    return [(round_half("Lemon half", rad, H, YELLOW, [(CREAM, face)], mags), 2)]


def kiwi(k, mags):
    R, H = 25.0 * k, 33.0 * k
    rad = lambda th, z: R * np.clip(1 - (z / H) ** 2.2, 0.0, 1.0) ** 0.5 + 0 * th                # noqa: E731
    Rf = R - CHAMFER
    flesh = disc(Rf - 1.4)
    core = polar_shape(lambda th: 0.27 * Rf * (1 + 0.08 * np.cos(6 * th)))
    pips = seeds_round(14, 0.5 * Rf, 4.2 * k + 0.6, 2.0 * k + 0.5)
    tip = disc(2.2 * k + 0.8)
    return [(round_half("Kiwi half", rad, H, BROWN, [(GREEN, flesh), (CREAM, core), (SEED, pips)], mags,
                        extra=[(BROWN, lambda b: shell_on(b, H, R, tip, 1.0, 0.9))]), 2)]


def star_fruit(k, mags):
    R, L, inner = 31.0 * k, 26.0 * k, 0.56
    a = math.radians(90 - 72)                                          # (the magnets go in two arms, mirrored across x = 0)
    rr = 0.36 * R
    while mags:                                                        # (small sizes with big magnets: a spot that fits, or a
        face = polar_shape(lambda th: star_r(th, R, inner) - CHAMFER)  #  slightly bigger star fruit)
        ok = [r for r in np.linspace(0.3, 0.62, 17) * R
              if (disc(mags.d / 2 + WALL + 0.4).translate((r * math.cos(a), r * math.sin(a))) - face).area() < 0.01
              and 2 * r * math.cos(a) - mags.d >= 2.0]
        if ok:
            rr = ok[0]
            break
        R, L = R * 1.06, L * 1.06

    def rad(th, z):
        u = z / L
        s = 1 - 0.18 * u ** 2
        if u > 0.6:                                                    # (the end rounds over)
            s *= max(0.02, 1 - ((u - 0.6) / 0.4) ** 2) ** 0.35
        return star_r(th, R, inner) * s
    Rf = lambda th: star_r(th, R, inner) - CHAMFER                                                  # noqa: E731
    inset = polar_shape(lambda th: Rf(th) - 2.6)
    pips = makers.union(*[seed(3.6 * k + 0.6, 1.7 * k + 0.4).translate((0.0, 0.22 * R)).rotate(72.0 * j) for j in range(5)])
    spots = (rr * math.cos(a), rr * math.sin(a))
    return [(round_half("Star fruit half", rad, L, YELLOW, [(CREAM, inset), (BROWN, pips)], mags, spots), 2)]


def tomato(k, mags):
    R = 32.0 * k
    Ht, Hb = 25.0 * k, 23.0 * k

    def rad_for(H, lobes):
        return lambda th, z: R * np.clip(1 - (z / H) ** 2, 0.0, 1.0) ** 0.5 * (1 + lobes * (0.3 + z / H) * np.cos(6 * th))
    Rf = R - CHAMFER
    walls = disc(Rf)
    room = makers.oval(0.42 * Rf, 0.27 * Rf).translate((0.0, 0.52 * Rf))
    chambers = makers.union(*[room.rotate(72.0 * j) for j in range(5)])
    pips = makers.union(*[seed(3.0 * k + 0.6, 1.7 * k + 0.4).rotate(90 + d).translate((dx, 0.52 * Rf)).rotate(72.0 * j)
                          for j in range(5) for d, dx in ((-25, -0.09 * Rf), (25, 0.09 * Rf))])
    regs = [(RED, walls), (ORANGE, chambers), (CREAM, pips)]
    calyx = polar_shape(lambda th: star_r(th, 12.0 * k, 0.3, sharp=2.2))
    top = round_half("Tomato top", rad_for(Ht, 0.025), Ht, RED, regs, mags,
                     extra=[(GREEN, lambda b: shell_on(b, Ht, R, calyx, 1.2, 0.55)),
                            (GREEN, stem(1.9 * k + 0.6, Ht - 1.0, Ht + 4.0 * k))])
    bot = round_half("Tomato bottom", rad_for(Hb, 0.02), Hb, RED, regs, mags)
    return [(top, 1), (bot, 1)]


def apple(k, mags):
    R = 35.0 * k
    Ht, Hb = 33.0 * k, 28.0 * k
    lobe = lambda th: 1 + 0.016 * np.cos(5 * (th - math.pi / 2))                                                             # noqa: E731
    top_r = lambda th, z: R * np.clip(1 - (z / Ht) ** 2.6, 0.0, 1.0) ** 0.5 * lobe(th)                       # noqa: E731
    bot_r = lambda th, z: R * np.clip(1 - (z / Hb) ** 2, 0.0, 1.0) ** 0.5 * (1 - 0.12 * z / Hb) * lobe(th)  # noqa: E731
    Rf = R - CHAMFER
    flesh = polar_shape(lambda th: R * lobe(th) - CHAMFER - 2.8)
    core = polar_shape(lambda th: star_r(th, 0.36 * Rf, 0.42, sharp=1.2))
    line = core - core.offset(-1.3, ROUND)
    pips = makers.union(*[seed(5.0 * k + 0.6, 2.8 * k + 0.4).rotate(180).translate((0.0, 0.25 * Rf)).rotate(72.0 * j) for j in range(5)])
    regs = [(CREAM, flesh), (WOOD, line), (SEED, pips)]
    dimple = 5.5 * k
    tb = loft(top_r, Ht)
    tb = tb - M.cylinder(dimple + 1.0, 0.0, dimple + 1.0, 48).translate((0, 0, Ht - dimple))
    top = piece("Apple top", tb, RED, face_of(top_r), regs, mags, (mags.spread(R) if mags else 0.4 * R, 0.0),
                [(BROWN, stem(1.8 * k + 0.6, Ht - dimple - 0.5, Ht + 6.0 * k))])
    bb = loft(bot_r, Hb)
    bd = 3.0 * k
    bb = bb - M.cylinder(bd + 1.0, 0.0, bd + 1.0, 48).translate((0, 0, Hb - bd))
    blossom = polar_shape(lambda th: star_r(th, 3.2 * k + 0.8, 0.4, sharp=1.0))
    bot = piece("Apple bottom", bb, RED, face_of(bot_r), regs, mags, (mags.spread(R) if mags else 0.4 * R, 0.0),
                [(BROWN, extrude(blossom, 1.0 * k + 0.4, Hb - bd - 0.4))])
    return [(top, 1), (bot, 1)]


def watermelon(k, mags):
    """A half slice of watermelon in two quarters, each standing on its cut edge (the quarter's straight edges: one along the
    bed, the cut face; one upright, the slice's flat bottom). The colours run right through, so both big faces show them."""
    Rw = 84.0 * k
    rind, band = 7.0 * k, 4.5 * k
    t = 24.0 * k
    if mags:                                                       # (thick enough for the two magnets side by side, 3 mm apart)
        t = max(t, 2 * (mags.d + 1.5 + WALL + 1.0))
    soft = 1.8
    quarter = makers.poly([(0, 0)] + [(Rw * math.cos(a), Rw * math.sin(a)) for a in np.linspace(0, math.pi / 2, 72)])
    quarter = quarter.offset(-4.0, ROUND).offset(4.0, ROUND)
    inner = quarter ^ disc(Rw - rind, 180)
    flesh = quarter ^ disc(Rw - rind - band, 180)
    pips = []
    for r, a in ((0.42, 30), (0.42, 62), (0.66, 18), (0.66, 46), (0.66, 74), (0.24, 46)):
        ar = math.radians(a)
        pips.append(seed(6.0 * k + 0.6, 3.4 * k + 0.4).rotate(a - 90 + 180).translate((r * Rw * math.cos(ar), r * Rw * math.sin(ar))))
    pips = makers.union(*pips)
    # the slab: rounded edges on both big faces
    half = makers.soft_extrude(quarter, t / 2 + 0.01, 0.0, soft)
    env = half.translate((0, 0, t / 2 - 0.01)) + half.mirror((0, 0, 1)).translate((0, 0, t / 2 + 0.01))

    def stand(sol):                                                # 2D (u along the bed, v up), thickness w -> world (w, u, v)
        return sol.transform(np.array([[0, 0, 1, -t / 2], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))
    regions = disjoint([(GREEN, quarter), (CREAM, inner), (RED, flesh), (SEED, pips)], quarter.offset(1.0, ROUND))
    solids = [(slot, extrude(cs, t + 0.02, -0.01) ^ env) for slot, cs in regions]
    py = 0.45 * Rw                                                 # (the magnets' spot along the cut edge, in the red)
    px = (mags.d / 2 + 1.5) if mags else 6.0
    holes = mags.pockets(px, py) if mags else M()
    parts = [(slot, tidy(stand(sol)) - holes, "Watermelon quarter") for slot, sol in solids]
    parts = [p for p in parts if not p[1].is_empty()]
    return [({"name": "Watermelon quarter", "parts": parts, "spots": (px, py), "top": None, "lie": t}, 2)]


def loaf(k, mags):
    """A loaf in four: two ends and two slices. Every piece stands on a cut face; the slices have magnets at both faces."""
    W, Hl = 80.0 * k, 74.0 * k
    base = makers.rounded_rect(W, 0.62 * Hl, 7.0 * k).translate((0, 0.31 * Hl))
    dome = makers.oval(W * 1.08, 0.66 * Hl).translate((0, 0.62 * Hl))
    outline = makers.union(base, dome ^ makers.rounded_rect(W * 1.2, Hl, 1).translate((0, 0.5 * Hl + 0.2 * Hl)))
    outline = outline.offset(-3.0, ROUND).offset(3.0, ROUND)
    outline = makers.centred(outline)
    crust = 4.0 * k
    crumb = outline.offset(-crust, ROUND)
    holes_cs = makers.union(*[disc(r * k + 0.4).translate((x * W, y * Hl)) for x, y, r in
                              ((-0.2, 0.1, 1.6), (0.15, -0.12, 1.3), (0.05, 0.22, 1.1), (-0.05, -0.25, 1.2), (0.25, 0.15, 1.0))])
    face = outline.offset(-CHAMFER, ROUND)
    regs = [(CREAM, crumb), (WOOD, holes_cs)]
    px = mags.spread(W / 2) if mags else 0.4 * W / 2
    spots = (min(px, W / 2 - crust - (mags.d / 2 if mags else 4) - WALL), 0.0)
    # the ends: the crust's rounded end at the top
    Le = 26.0 * k
    end = _foot(outline, Le, soft=min(9.0 * k, Le * 0.6))
    heel = piece("Loaf end", end, BROWN, face, regs, mags, spots)
    # the slices: crust and crumb right through, a second cut face at the top
    Ts = round(16.0 * k / LAYER) * LAYER
    if mags:
        Ts = max(Ts, round((2 * (COVER + mags.deep) + 1.2) / LAYER + 0.5) * LAYER)
    env = _foot(outline, Ts, soft=1.4)
    crust_sol = env - extrude(crumb, Ts + 1, -0.5)
    crumb_sol = env ^ extrude(crumb, Ts + 1, -0.5)
    holes_sol = (env ^ extrude(holes_cs ^ crumb.offset(-0.5, ROUND), Ts + 1, -0.5))
    crumb_sol = crumb_sol - holes_sol
    holes = M()
    if mags:
        holes = mags.pockets(*spots) + mags.pockets(*spots, top=Ts)
    parts = [(BROWN, tidy(crust_sol) - holes, "Loaf slice"), (CREAM, tidy(crumb_sol) - holes, "Loaf slice"),
             (WOOD, tidy(holes_sol) - holes, "Loaf slice")]
    sl = {"name": "Loaf slice", "parts": [p for p in parts if not p[1].is_empty()], "spots": spots, "top": Ts}
    return [(heel, 2), (sl, 2)]


def _foot(cs, h, soft):
    """A part standing on a cut face: the 45 degree chamfer at the bed, and the top edge rounded over."""
    return extrude(cs.offset(-CHAMFER, ROUND), CHAMFER + 0.01) + makers.soft_extrude(cs, h - CHAMFER, CHAMFER, soft)


def carrot(k, mags):
    Rc = 19.0 * k
    Lt, Lu = 82.0 * k, 44.0 * k

    def tip_r(th, z):
        u = z / Lt
        r = Rc * (1 - 0.86 * u ** 1.25) - 0.5 * np.clip(np.cos(2 * math.pi * z / (11.0 * k)) - 0.6, 0, None)
        return r * (1 + 0.02 * np.cos(3 * (th - math.pi / 2) + z / 9))

    def top_r(th, z):
        u = z / Lu
        r = Rc * (1 + 0.05 * u) * np.clip(1 - np.clip((u - 0.7) / 0.3, 0, 1) ** 2, 0.0, 1.0) ** 0.5
        r = np.maximum(r, 0.42 * Rc) if u >= 1.0 - 1e-6 else r
        return r * (1 + 0.02 * np.cos(3 * (th - math.pi / 2) + z / 9)) - 0.5 * np.clip(np.cos(2 * math.pi * z / (11.0 * k)) - 0.6, 0, None) * (u < 0.8)
    Rf = Rc - CHAMFER
    core = polar_shape(lambda th: 0.48 * Rf * (1 + 0.05 * np.cos(5 * (th - math.pi / 2))))
    regs = [(YELLOW, core), (ORANGE, disc(0.2 * Rf))]
    spots = (max(mags.d / 2 + 1.0, 0.4 * Rc) if mags else 0.4 * Rc, 0.0)
    tip = round_half("Carrot tip", tip_r, Lt, ORANGE, regs, mags, spots)
    body = loft(top_r, Lu * 0.985)
    ztop = Lu * 0.985
    leaves = []
    for turn, hh, lean in ((0, 34.0, 0.0), (60, 28.0, 0.22), (120, 24.0, -0.22)):
        hh *= k
        w0, w1 = 5.0 * k + 1.0, 9.0 * k + 2.0
        right, left = [], []
        for v in np.linspace(0, hh, 24):                               # (widens slowly, then rounds to a point: never past 45 degrees)
            f = v / hh
            half = (w0 / 2 + (w1 - w0) / 2 * min(1.0, f / 0.5)) * (1 if f < 0.6 else max(0.12, math.sqrt(max(0.0, 1 - ((f - 0.6) / 0.4) ** 2))))
            right.append((lean * v + half, v))
            left.append((lean * v - half, v))
        pts = right + left[::-1]
        leaf = makers.poly(pts).offset(-0.6, ROUND).offset(0.6, ROUND)
        slab = extrude(leaf, 4.0 * k + 1.0).translate((0, 0, -(4.0 * k + 1.0) / 2))
        slab = slab.rotate((90, 0, 0)).rotate((0, 0, turn)).translate((0, 0, ztop - 2.0))
        leaves.append(slab)
    top = piece("Carrot top", body, ORANGE, face_of(top_r), regs, mags, spots, [(GREEN, makers.union_solids(leaves))])
    return [(top, 1), (tip, 1)]


BUILD = {"orange": orange, "lemon": lemon, "kiwi": kiwi, "star_fruit": star_fruit, "watermelon": watermelon,
         "tomato": tomato, "apple": apple, "loaf": loaf, "carrot": carrot}


# ----------------------------------------------------------------------------
# The board and the knife
# ----------------------------------------------------------------------------
def board(Wb, Db, T=10.0):
    """A cutting board with soft corners, a hand hole at one end and a groove round the top."""
    from .take_apart import plate
    outline = makers.rounded_rect(Wb, Db, 14.0)
    hole = makers.rounded_rect(14.0, Db * 0.34, 7.0).translate((Wb / 2 - 18.0, 0))
    b = plate(outline - hole, T, soft=2.4)
    groove_out = makers.rounded_rect(Wb - 70.0, Db - 22.0, 10.0).translate((-14.0, 0))
    groove = groove_out - groove_out.offset(-3.0, ROUND)
    return b - extrude(groove, 1.6, T - 1.4)


def knife():
    """A chunky play knife lying flat: a fat round handle and a thick blade with a blunt, rounded edge (it wedges between
    the pieces; it can't cut anything). Returns (handle, blade)."""
    Lh, Wh, Th = 86.0, 26.0, 18.0
    Lb, Wb = 104.0, 32.0
    handle_cs = makers.rounded_rect(Lh, Wh, Wh / 2).translate((Lh / 2, 0))
    handle = makers.soft_extrude(handle_cs, Th, 0.0, soft=7.0)
    pts = [(-Lb + 14.0, -Wb / 2), (2.0, -Wb / 2), (2.0, Wb / 2 - 2.0)]
    for a in np.linspace(0, 1, 20):                                  # (the spine sweeps down to a round nose)
        x = 2.0 - a * (Lb - 2.0)
        pts.append((x, Wb / 2 - 2.0 - 8.0 * a ** 2))
    blade_cs = makers.poly(pts).offset(-6.0, ROUND).offset(6.0, ROUND)
    spine, edge = 6.5, 2.6
    blade = makers.soft_extrude(blade_cs, spine, 0.0, soft=1.0)
    # (the top slopes from the spine down to the edge along -y)
    slope = (spine - edge) / Wb
    cut = M.cube((Lb + 40, Wb * 3, 20)).translate((-Lb - 20, -Wb * 1.5, 0))
    cut = cut.rotate((-math.degrees(math.atan(slope)), 0, 0)).translate((0, 0, edge + slope * Wb / 2))
    blade = blade - cut
    bolster = makers.soft_extrude(makers.rounded_rect(8.0, Wh + 4.0, 4.0).translate((0, 0)), 12.0, 0.0, soft=2.5)
    handle = handle + bolster
    return handle, blade - handle


# ----------------------------------------------------------------------------
# Laying things out
# ----------------------------------------------------------------------------
def solid_of(p):
    return M.batch_boolean([s for _, s, _ in p["parts"]], manifold3d.OpType.Add)


def flipped(p):
    """A piece turned over onto its cut face (face up, as it is seen and as it goes onto another piece)."""
    out = []
    for slot, s, n in p["parts"]:
        out.append((slot, s.rotate((0, 180, 0)), n))
    z0 = min(s.bounding_box()[2] for _, s, _ in out)
    return [(sl, s.translate((0, 0, -z0)), n) for sl, s, n in out]


def _shown(food, pieces, at):
    """How a food is shown: halves side by side (one face up, one dome up), the watermelon quarters lying as a half slice,
    the loaf and carrot in a row with their pieces a little apart."""
    x0, y0 = at
    out = []

    def put(parts, dx, dy, dz=0.0):
        for sl, s, n in parts:
            out.append((sl, s.translate((x0 + dx, y0 + dy, dz)), n))
    flat = [p for p, q in pieces for _ in range(q)]
    if food == "watermelon":
        # standing, a quarter's cut face is on the bed (z = 0) and the slice's flat edge is at y = 0; lying, the cut face goes
        # to x = 0 (a quarter turn round y) and the two quarters lie back to back, making the half slice
        p = flat[0]
        t = p["lie"]
        a = [(sl, s.rotate((0, 90, 0)).translate((1.5, 0, t / 2)), n) for sl, s, n in p["parts"]]
        b = M.batch_boolean([s for _, s, _ in a], manifold3d.OpType.Add).bounding_box()
        a = [(sl, s.translate((0, -(b[1] + b[4]) / 2, -b[2])), n) for sl, s, n in a]
        put(a, 0, 0)
        put([(sl, s.mirror((1, 0, 0)), n) for sl, s, n in a], 0, 0)
        return out
    if food == "loaf":                                                 # (every piece crumb face up, in a row)
        x = 0.0
        sols = []
        for p in [flat[0], flat[2], flat[3], flat[1]]:
            parts = flipped(p) if p["top"] is None else p["parts"]
            b = M.batch_boolean([s for _, s, _ in parts], manifold3d.OpType.Add).bounding_box()
            sols += [(sl, s.translate((x - b[0], 0, 0)), n) for sl, s, n in parts]
            x += b[3] - b[0] + 6.0
        bb = M.batch_boolean([s for _, s, _ in sols], manifold3d.OpType.Add).bounding_box()
        put([(sl, s.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, 0)), n) for sl, s, n in sols], 0, 0)
        return out
    if food == "carrot":
        order = flat
        x = 0.0
        sols = []
        for k, p in enumerate(order):
            parts = p["parts"]
            if k == 0:
                parts = flipped(p)                                     # (the first piece's cut face looks along +x, at the next)
            # lying along x: z (up as printed) becomes x
            lie = [(sl, s.rotate((0, 90, 0)), n) for sl, s, n in parts]
            b = M.batch_boolean([s for _, s, _ in lie], manifold3d.OpType.Add).bounding_box()
            lie = [(sl, s.translate((x - b[0], 0, -b[2])), n) for sl, s, n in lie]
            x += b[3] - b[0] + (4.0 if k == 1 else 1.0)
            sols += lie
        bb = M.batch_boolean([s for _, s, _ in sols], manifold3d.OpType.Add).bounding_box()
        put([(sl, s.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, 0)), n) for sl, s, n in sols], 0, 0)
        return out
    a, b = flat[0], flat[1]
    if food in ("tomato", "apple"):                                    # (the top dome up, to show its stem; the bottom face up)
        a, b = b, a
    fa = flipped(a)
    ba = solid_of(a).bounding_box()
    w = ba[3] - ba[0]
    put(fa, -w / 2 - 3, 0)
    put(b["parts"], w / 2 + 3, 0)
    return out


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def foods_chosen(s):
    return [f for f in FOODS if s.get(f)]


def play_food(s, output, folder=None, bed=None):
    from . import calibrate, project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    mags = Magnets(s["magnets"], fit)
    k = float(s["size"]) / 70.0
    chosen = foods_chosen(s)
    if not chosen and s["board"] == "none" and not s["knife"]:
        made.warnings.append("Tick at least one food, the board or the knife.")
        return made
    items, shown = [], []
    cells = []
    for food in chosen:
        pieces = BUILD[food](k, mags)
        for p, q in pieces:
            items.append({"id": p["name"], "solids": [solid_of(p)], "qty": q, "colored": [(sl, so) for sl, so, _ in p["parts"]]})
        cells.append(_shown(food, pieces, (0.0, 0.0)))
    # the picture: the board in the middle with the knife on it, the foods round it in rows
    boxes = []
    for c in cells:
        b = M.batch_boolean([sol for _, sol, _ in c], manifold3d.OpType.Add).bounding_box()
        boxes.append(b)
    Wb = min(bed[0] - 10.0, max(180.0, 3.0 * 70.0 * k + 20.0))
    Db = min(bed[1] - 10.0, round(Wb * 0.62))
    T = 10.0
    if s["board"] == "board":
        bd = board(Wb, Db, T)
        items.append({"id": "Cutting board", "solids": [bd], "qty": 1, "colored": [(WOOD, bd)]})
        shown.append((WOOD, bd, "Cutting board"))
    if s["knife"]:
        handle, blade = knife()
        items.append({"id": "Play knife", "solids": [handle + blade], "qty": 1, "colored": [(ORANGE, handle), (CREAM, blade)]})
        on = T if s["board"] == "board" else 0.0
        at = (9.0, -Db * 0.16, on)                                      # (the knife's middle over the board's middle)
        shown.append((ORANGE, handle.translate(at), "Play knife"))
        shown.append((CREAM, blade.translate(at), "Play knife"))
    # foods in a ring of rows: above the board, then below it
    rows, row, row_w = [], [], 0.0
    limit = max(1.45 * Wb, 300.0)
    for c, b in zip(cells, boxes):
        w = b[3] - b[0]
        if row and row_w + w > limit:
            rows.append(row)
            row, row_w = [], 0.0
        row.append((c, b))
        row_w += w + 14.0
    if row:
        rows.append(row)
    y_up, y_down = Db / 2 + 14.0, -Db / 2 - 14.0
    for n, row in enumerate(rows):
        depth = max(b[4] - b[1] for _, b in row)
        total = sum(b[3] - b[0] for _, b in row) + 14.0 * (len(row) - 1)
        x = -total / 2
        if n % 2 == 0:
            y = y_up + depth / 2
            y_up += depth + 14.0
        else:
            y = y_down - depth / 2
            y_down -= depth + 14.0
        for c, b in row:
            dx, dy = x - b[0], y - (b[1] + b[4]) / 2
            for sl, sol, nm in c:
                shown.append((sl, sol.translate((dx, dy, 0)), nm))
            x += b[3] - b[0] + 14.0
    plates = project.pack(items, bed)
    made.plates = []
    for i, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{i + 1}", "title": f"Plate {i + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    made.preview = shown
    made.palette = list(PALETTE)
    made.view = 0.35
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Make the food smaller.")
    _notes(made, s, mags, chosen, plates, fit)
    return made


def _notes(made, s, mags, chosen, plates, fit):
    names = [FOODS[f][2:] if FOODS[f].startswith("A ") else FOODS[f][3:] for f in chosen]
    if names:
        made.notes.append("Play food that comes apart when it's \"cut\": " + ", ".join(names[:-1]) + (" and " if len(names) > 1 else "")
                          + names[-1] + ". The knife slides into the join and the pieces come apart; push them together and "
                          + ("the magnets snap them back." if mags else "they sit back together."))
    made.notes.append(f"Everything prints with no supports, on {len(plates)} plate{'s' if len(plates) != 1 else ''}: halves cut face "
                      "down (the face comes out smooth, with its colours in the first layers), the watermelon quarters standing on "
                      "their cut edge, the bread and carrot pieces standing on a cut face, the board and knife flat.")
    made.notes.append("Colours: " + "; ".join(f"filament {n} {NAMES[n - 1]}" for n in range(1, 9)) + ". The cut faces need a "
                      "printer that changes colour; with one colour the faces are plain but the shapes still read.")
    if mags:
        d, h = mags.size
        pause = f"{mags.low():.1f} mm"
        made.notes.append(f"Magnets: you need {_count(chosen) * 2} round magnets {d:g} x {h:g} mm (two in every cut face). Set a "
                          f"pause in your slicer at {pause}: when it stops, drop a magnet into every pocket and let it carry on; "
                          "the printer seals them in. "
                          + ("The bread's middle slices have pockets at their top face too: give their plate a second pause at "
                             f"{_slice_top(s, mags):.1f} mm and fill those the same way (the other pieces on that plate just carry on). " if "loaf" in chosen else "")
                          + "Pockets are " + f"{mags.d:.2f}" + f" mm across (your push fit of {fit:g} mm a side, plus a little).")
        made.notes.append("Which way up: keep the magnets in one stack. For each face, take the top magnet off the stack and put it in "
                          "the pocket with the little notch without turning it over; take the next one, turn it over, and put it in "
                          "the plain pocket. Do every face the same way and any piece snaps onto any other piece of that food. Check "
                          "the first two halves pull together before the printer covers them.")
        made.notes.append("Magnet warning: swallowed magnets are very dangerous (two can pull together through the gut). Keep these "
                          "away from small children and anyone who puts toys in their mouth, play with a grown-up nearby, check "
                          "now and then that no magnet shows or rattles, and throw away any piece that cracks.")
    made.notes.append("Pretend food for play only: not for real food or for cutting anything. The knife's edge is thick and "
                      "rounded.")


def _count(chosen):
    """How many cut faces the chosen foods have (each has two magnets)."""
    faces = {"orange": 2, "lemon": 2, "kiwi": 2, "star_fruit": 2, "watermelon": 2, "tomato": 2, "apple": 2, "loaf": 6, "carrot": 2}
    return sum(faces[f] for f in chosen)


def _slice_top(s, mags):
    k = float(s["size"]) / 70.0
    Ts = round(16.0 * k / LAYER) * LAYER
    Ts = max(Ts, round((2 * (COVER + mags.deep) + 1.2) / LAYER + 0.5) * LAYER)
    return Ts - COVER


def _join():
    fields = [CHECK(f, label, f in ON_AT_START) for f, label in FOODS.items()]
    makers.TEMPLATES["play_food"] = {
        "title": "Play food that cuts", "group": GROUP, "outputs": ["3d"], "build": play_food,
        "about": "Pretend fruit, veg and bread in halves and slices that a child cuts with a chunky play knife; magnets sealed "
                 "inside snap the pieces back together. The cut faces are printed in colour (segments, seeds, a star of pips). "
                 "No supports.",
        "fields": fields + [MM("size", "Size (an orange across)", 70, 50, 90, step=1),
                            CHOICE("magnets", "Magnets", "8x3", MAGNETS),
                            CHOICE("board", "Board", "board", BOARDS),
                            CHECK("knife", "A chunky play knife", True)]}


_join()
