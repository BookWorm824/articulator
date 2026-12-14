"""Building play set (Post 49, Build list 60): chunky world blocks and flat animals that stand in slots, for ages 3-6.

  floes     ice floes with soft faceted sides that lean in like real ice: a big and a middle floe with a smaller step on
            top (in one print), a small floe, and a water pool. Snow-white tops on ice-blue sides. Slots in the low
            ledges for the animals (and one on the big floe's step, its stage), round pegs on top for blocks and planks,
            sockets underneath so a floe sits up on snow-block pillars or on the small floe
  planks    little boardwalk bridges in a warm wood colour with board lines across, two holes at each end that drop over
            the pegs of two floes
  blocks    snow blocks like big bricks: two pegs on top, two sockets underneath
  mounds    little snow mounds with one slot, so an animal can stand anywhere (sockets underneath: they sit on pegs too)
  numbers   number tiles (1-5 or 1-10) with the number inlaid flush; a socket pair underneath so a tile can sit on pegs
  animals   flat silhouettes 8 mm thick, every colour going right through so both sides look the same. Each stands on its
            own little snow drift with a tab under it that goes into a slot

One peg size for every join (10 mm across, 4 mm tall) and one slot size for every animal; the play in both comes from
your push fit and never scales. Everything prints flat on its biggest face with no supports, in four colours (the
theme's own: ChatGPT's brief in research/play-set-art-direction.md, its target picture look/play-set-target.png).
Themes: arctic first; a theme is one entry in THEMES (colours, piece names, its animals), so more can follow.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, F, extrude, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
GROUP = "Dollhouses and toys"

# the four colours (filament slots)
WHITE, BLUE, DARK, WOOD = 1, 2, 3, 4

# sizes (mm), never scaled
PEG_R, PEG_H = 5.0, 4.0          # every peg
PITCH = 24.0                     # pegs come in pairs this far apart
SOCK_D = PEG_H + 0.6             # how deep a socket's straight part is (then a pointed roof)
T = 8.0                          # the animals' thickness
TAB_W = 24.0                     # the tab under every animal (and the slot it goes into is this plus the push fit)
SLOT_D = 8.0                     # how deep the slots are
TAB_H = SLOT_D - 0.6             # the tab stops short of the slot's floor, so the drift sits on the surface
DRIFT = 5.0                      # the snow drift each animal stands on
LEDGE = 18.0                     # a floe's low level
STEP = 16.0                      # the step on top
CAP = 4.0                        # the white top layer of every floe level
LEAN = 3.0                       # how far a floe's sides lean in from bottom to top
INLAY = 1.0                      # inlaid numbers and faces: five 0.2 mm layers
BLOCK = (48.0, 32.0, 24.0)
TILE = (42.0, 42.0, 12.0)
PLANK_W, PLANK_T = 32.0, 10.0
PLANKS = (110.0, 150.0, 190.0)
MOUND = (72.0, 52.0, 18.0)
FONT = "Fredoka Bold"

NUMBERS = {"none": "No number tiles", "5": "Numbers 1 to 5", "10": "Numbers 1 to 10"}
FISH = {"chunky": "Chunky fish (bigger than the small-parts size check)",
        "little": "Little fish (they fit the small-parts size check: not for under-3s)"}


# ----------------------------------------------------------------------------
# 2D helpers
# ----------------------------------------------------------------------------
def E(cx, cy, rx, ry, rot=0.0):
    return CS.circle(1.0, 72).scale((rx, ry)).rotate(rot).translate((cx, cy))


def C(cx, cy, r):
    return CS.circle(r, 64).translate((cx, cy))


def R(x0, y0, x1, y1, r=0.0):
    if r <= 0.01:
        return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))
    return makers.rounded_rect(x1 - x0, y1 - y0, r).translate(((x0 + x1) / 2, (y0 + y1) / 2))


def P(pts, r=0.0):
    cs = makers.poly(pts)
    return cs.offset(-r, ROUND).offset(r, ROUND) if r > 0 else cs


def H(*shapes):
    return CS.batch_hull(list(shapes))


def smooth(cs, inside=2.0, outside=1.0):
    """Fill the little nicks where shapes meet (`inside`) and round the sharp outside corners (`outside`)."""
    if inside > 0:
        cs = cs.offset(inside, ROUND).offset(-inside, ROUND)
    if outside > 0:
        cs = cs.offset(-outside, ROUND).offset(outside, ROUND)
    return cs


def smile(cx, cy, r, w=1.5, spread=55.0):
    """A little smile: an arc under (cx, cy), `w` wide with round ends."""
    pts = [(cx + r * math.sin(math.radians(a)), cy - r * math.cos(math.radians(a))) for a in np.linspace(-spread, spread, 24)]
    out = makers.union(*[C(x, y, w / 2) for x, y in pts])
    return makers.union(out, *[H(C(*a, w / 2), C(*b, w / 2)) for a, b in zip(pts, pts[1:])])


def prism(cs, z0, z1):
    return extrude(cs, z1 - z0, z0)


def slab(cs, h, soft=1.0, chamfer=0.6):
    """A flat shape `h` tall on the bed: a small 45 degree chamfer at the bottom, rounded over at the top."""
    k = 3
    base = makers.union_solids([extrude(cs.offset(-(chamfer - chamfer * i / k), ROUND), chamfer / k + 0.01, chamfer * i / k)
                                for i in range(k)])
    return base + makers.soft_extrude(cs, h - chamfer, chamfer, soft)


def words(text, mm):
    from . import text2d
    cs = text2d.text_shape(str(text), FONT, mm)
    return CS() if cs.is_empty() else makers.centred(makers.sturdy(cs, 1.2))


def fit_in(cs, w, h):
    sw, sh = makers.size_of(cs)
    k = min(1.0, w / max(sw, 1e-6), h / max(sh, 1e-6))
    return cs.scale((k, k))


# ----------------------------------------------------------------------------
# The animals: drawn from the side facing right, standing on y = 0 (the top of their snow drift is y = DRIFT)
# Each returns {slot: shape}; WHITE is the drift (added by animal()), the body colour is whatever is left.
# ----------------------------------------------------------------------------
def _bear():
    body = E(-2, 33, 34, 19)
    hump = E(8, 37, 22, 18)
    head = C(37, 43, 14.0)
    snout = E(49, 39, 10.0, 7.5, -6)
    ear = C(31, 55, 5.5)
    legs = R(-34, DRIFT - 1, -15, 28, 6) + R(12, DRIFT - 1, 31, 30, 6)
    tail = C(-35, 39, 5.0)
    shape = smooth(makers.union(body, hump, head, snout, ear, legs, tail), 3.0, 1.0)
    return shape, {DARK: C(58, 41, 3.4) + C(42, 47.5, 2.5) + smile(52, 38, 4.2, 1.4, 50)}, WHITE


def _penguin():
    body = H(E(0, 25, 17, 21), C(2, 47, 12))
    shape = smooth(body + P([(10, 51), (10, 43), (22, 46)], 1.0), 1.5, 0.6)
    belly = H(E(5, 22, 11, 15), C(7, 40, 7.5)) ^ body.offset(-2.5, ROUND)
    feet = E(-5, DRIFT + 2.0, 8, 3.5) + E(9, DRIFT + 2.0, 8, 3.5)
    shape = smooth(shape + feet, 1.0, 0.0)
    beak = P([(9, 51), (9, 43), (22, 46.5)], 1.0) - body
    eye = C(6, 48, 3.4)
    return shape, {WHITE: belly + eye - C(7, 48.3, 1.7), WOOD: beak + feet, DARK: C(7, 48.3, 1.7)}, DARK


def _seal():
    body = H(C(-26, 12, 7.5), E(2, 15, 22, 11))
    neck = H(E(12, 19, 11, 10), C(26, 31, 12))
    tail = E(-37, 18, 8, 4.2, 35) + E(-37, 8.5, 8, 4.2, -25)
    flipper = E(12, DRIFT + 3.0, 10, 4.0, -15)
    shape = smooth(makers.union(body, neck, tail, flipper), 3.0, 0.8)
    muzzle = (E(32.0, 26.0, 4.4, 3.4) + E(36.5, 25.5, 4.2, 3.2)) ^ shape.offset(-1.2, ROUND)
    nose = C(36.0, 29.6, 1.9)
    return shape, {DARK: nose + C(27, 35.5, 2.3), WHITE: muzzle}, BLUE


def _fox():
    body = E(-2, 26, 22, 11.5)
    legs = R(-22, DRIFT - 1, -10, 26, 5) + R(8, DRIFT - 1, 19, 26, 5)
    head = C(24, 40, 10.5)
    snout = H(C(28, 37, 6.5), C(39, 36.5, 3.5))
    ears = P([(13, 44), (16, 62), (27, 47)], 2.2) + P([(22, 47), (31, 61), (34, 43)], 2.2)
    tail = E(-27, 38, 9.0, 16.5, 28)
    shape = smooth(makers.union(body, legs, head, snout, ears, tail), 2.5, 0.8)
    mask = (H(C(30, 36.5, 6.0), C(39, 36.5, 3.5)) + E(26, 35, 6, 4.5)) ^ shape.offset(-0.01, ROUND)
    tip = shape ^ E(-34.5, 52.5, 9.5, 8.5, 28)
    face = C(40.5, 37.5, 2.6) + C(27.5, 43, 2.3) + smile(33.5, 35.0, 3.5, 1.3, 45)
    return shape, {DARK: face, WHITE: mask + tip}, WOOD


def _orca():
    body = H(E(-2, 21, 34, 13), C(30, 22, 10))
    stem = H(C(-26, 22, 6), C(-40, 27, 3.5))
    fluke = P([(-37, 27), (-51, 39), (-45, 26), (-51, 14)], 2.8)
    fin = P([(-9, 30), (2, 52), (11, 31)], 3.2)
    flipper = E(10, 10, 9, 4.5, -25)
    shape = smooth(makers.union(body, stem, fluke, fin, flipper), 3.0, 0.8)
    belly = (E(14, 11, 26, 7.5, 6) ^ body.offset(-2.0, ROUND))
    patch = E(22, 26.5, 6.5, 3.3, -12)
    return shape, {WHITE: belly + patch - C(27.5, 21.5, 2.2), DARK: C(27.5, 21.5, 2.2)}, DARK


def _fish(little=False):
    k = 0.72 if little else 1.0
    body = E(2, DRIFT + 13, 17, 12.5)
    tail = P([(-10, DRIFT + 21), (-28, DRIFT + 27), (-23, DRIFT + 13), (-28, DRIFT + 0.5), (-10, DRIFT + 5)], 2.5)
    shape = smooth(body + tail, 2.5, 0.8)
    band = E(-2.5, DRIFT + 13, 5.5, 9.5) ^ body.offset(-1.5, ROUND)
    eye = C(10, DRIFT + 16, 2.6)
    out = shape, {BLUE: band, DARK: eye}, WOOD
    if little:
        sc = lambda cs: cs.translate((0, -DRIFT)).scale((k, k)).translate((0, DRIFT))   # noqa: E731 (the drift stays as tall)
        out = sc(shape), {s: sc(c) for s, c in out[1].items()}, WOOD
    return out


ARCHES = {"bear": (-24.5, 21.5)}
ANIMALS = {"bear": ("Polar bear", _bear), "penguin": ("Penguin", _penguin), "seal": ("Seal", _seal),
           "fox": ("Arctic fox", _fox), "orca": ("Orca", _orca), "fish": ("Fish", _fish)}

THEMES = {
    "arctic": {
        "name": "Arctic",
        "palette": ["#F4F1E8", "#78BED1", "#28343B", "#C98945"],
        "names": ["glacier white", "arctic blue", "polar charcoal", "amber wood"],
        "floe": "ice floe", "plank": "plank bridge", "block": "snow block", "mound": "snow mound", "pool": "water pool",
        "animals": ["bear", "penguin", "seal", "fox", "orca"],
    },
}


def animal(kind, little=False):
    """An animal lying flat as it prints (its side on the bed): [(slot, solid)], and its outline (to find its size)."""
    draw = ANIMALS[kind][1]
    shape, colours, body_slot = draw(little) if kind == "fish" else draw()
    arches = ARCHES.get(kind, ())
    feet = shape ^ R(-200, -1, 200, DRIFT + 2.0)
    fb = feet.bounds() if not feet.is_empty() else shape.bounds()
    x0, x1 = min(fb[0], -TAB_W / 2 - 4), max(fb[2], TAB_W / 2 + 4)
    drift = makers.poly([(x0, 0), (x1, 0), (x1, DRIFT - 2.0), (x1 - 4, DRIFT), (x0 + 4, DRIFT), (x0, DRIFT - 2.0)])
    drift = drift.offset(-1.5, ROUND).offset(1.5, ROUND) - shape
    tab = R(-TAB_W / 2, -TAB_H, TAB_W / 2, 0.5, 0) - R(-TAB_W / 2 - 1, -TAB_H - 1, TAB_W / 2 + 1, -TAB_H + 0.8).offset(0, ROUND)
    tab = tab + R(-TAB_W / 2 + 0.8, -TAB_H, TAB_W / 2 - 0.8, -TAB_H + 1.0, 0)        # (its bottom corners eased)
    outline = smooth(shape + drift, 0.6, 0.0)
    for x in arches:                                               # (a little arch between a pair of legs, open below)
        outline = outline - (R(x - 2.75, -1.0, x + 2.75, 16.0, 0) + C(x, 16.0, 2.75))
    outline = outline + tab
    whole = slab(outline, T, soft=1.2, chamfer=0.6)
    parts = {}
    used = CS()
    for slot, cs in colours.items():
        cs = (cs ^ outline) - used
        used = used + cs
        parts[slot] = parts.get(slot, CS()) + cs
    snow = (outline - shape - used)
    parts[WHITE] = parts.get(WHITE, CS()) + snow
    used = used + snow
    parts[body_slot] = parts.get(body_slot, CS()) + (outline - used)
    out = []
    for slot, cs in parts.items():
        if not cs.is_empty():
            sol = whole ^ prism(cs, -1, T + 1)
            if not sol.is_empty():
                out.append((slot, sol))
    return out, outline


def stand_up(sol, x, y, z, turn=0.0):
    """An animal drawn lying flat (as it prints) stood up: its feet line at (x, y, z), facing +x turned `turn` degrees."""
    m = np.array([[1, 0, 0, 0], [0, 0, -1, T / 2], [0, 1, 0, 0]], float)     # (x, y, z) -> (x, T/2 - z, y)
    return sol.transform(m).rotate((0, 0, turn)).translate((x, y, z))


# ----------------------------------------------------------------------------
# The blocks
# ----------------------------------------------------------------------------
def pebble(w, d, seed=0, facets=11):
    """The set's signature outline: a broad faceted ice pebble `w` x `d`, straight facets of uneven length, soft corners
    and one long flat facet at the front left."""
    rng = np.random.default_rng(seed + 7)
    angs = np.sort((np.arange(facets) + rng.uniform(-0.3, 0.3, facets)) / facets * 2 * math.pi)
    pts = []
    for a in angs:
        c, s = math.cos(a), math.sin(a)
        n = 2.8                                                    # (a little boxy, like a pebble)
        r = 1.0 / (abs(c) ** n + abs(s) ** n) ** (1.0 / n)
        r *= 1.0 + rng.uniform(-0.035, 0.035)
        pts.append((0.5 * w * r * c, 0.5 * d * r * s))
    cs = makers.poly(pts)
    flat = R(-w, -d, w, d).rotate(0) ^ makers.poly([(-w, -0.36 * d - w * 0.35), (w, -0.36 * d - w * 0.35 - w * 0.0),
                                                   (w, d), (-w, d)]).rotate(-18)
    cs = cs ^ flat if not (cs ^ flat).is_empty() else cs
    cs = cs.offset(-4.0, ROUND).offset(4.0, ROUND)
    b = cs.bounds()                                                # stretched back to exactly w x d
    cs = cs.scale((w / (b[2] - b[0]), d / (b[3] - b[1])))
    return makers.centred(cs)


def level(cs, z0, h, lean=LEAN, cap=CAP, soft=1.6):
    """One floe level: sides leaning in by `lean` from bottom to top. Returns (blue sides, white top) solids."""
    b = cs.bounds()
    w, d = b[2] - b[0], b[3] - b[1]
    top_scale = ((w - 2 * lean) / w, (d - 2 * lean) / d)
    hb = h - cap
    k_mid = (1 - (1 - top_scale[0]) * hb / h, 1 - (1 - top_scale[1]) * hb / h)
    base = cs.extrude(hb, scale_top=k_mid).translate((0, 0, z0))
    mid = cs.scale(k_mid)
    top = mid.scale((top_scale[0] / k_mid[0], top_scale[1] / k_mid[1]))
    cap_body = mid.extrude(cap - soft, scale_top=(top_scale[0] / k_mid[0], top_scale[1] / k_mid[1])).translate((0, 0, z0 + hb)) \
        + makers.soft_extrude(top, soft + 0.01, z0 + h - soft - 0.01, soft)
    return base, cap_body, top


def sockets(points, g):
    """Sockets cut from the bed up at `points`: a straight part, a steep pointed roof (prints with no supports), an eased mouth."""
    r = PEG_R + g
    one = M.cylinder(SOCK_D + 0.01, r, r, 48).translate((0, 0, -0.01)) + M.cylinder(r * 1.15, r, 0.0, 48).translate((0, 0, SOCK_D)) \
        + M.cylinder(0.6, r + 0.6, r, 48).translate((0, 0, -0.01))
    return makers.union_solids([one.translate((x, y, 0)) for x, y in points])


def pegs(points, z):
    one = makers.soft_extrude(CS.circle(PEG_R, 48), PEG_H + 0.01, -0.01, 1.0)
    return makers.union_solids([one.translate((x, y, z)) for x, y in points])


def pair(x, y, along=0.0):
    a = math.radians(along)
    dx, dy = PITCH / 2 * math.cos(a), PITCH / 2 * math.sin(a)
    return [(x - dx, y - dy), (x + dx, y + dy)]


def slot_cs(x, y, g, turn=0.0):
    return R(-TAB_W / 2 - g, -T / 2 - g, TAB_W / 2 + g, T / 2 + g, 0.6).rotate(turn).translate((x, y))


class Floe:
    """Where a floe's things are. kind: big / middle / small / pool."""
    SIZES = {"big": (188.0, 132.0, (108.0, 74.0)), "middle": (130.0, 100.0, (78.0, 56.0)),
             "small": (95.0, 74.0, None), "pool": (130.0, 96.0, None)}

    def __init__(self, kind, g):
        self.kind, self.g = kind, g
        w, d, step = self.SIZES[kind]
        self.w, self.d = w, d
        self.outline = pebble(w, d, seed={"big": 1, "middle": 2, "small": 3, "pool": 4}[kind])
        self.step = None
        self.h = 10.0 if kind == "pool" else LEDGE
        self.top = self.h
        if step:
            sw, sd = step
            self.step_at = (6.0, d * 0.11)
            self.step = pebble(sw, sd, seed=11 + len(kind)).rotate(-6).translate(self.step_at)
            self.top = LEDGE + STEP
        # slots (x, y, turn) on the low level, and peg pairs on the top
        if kind == "big":                                            # one slot on top of the step (the stage), two in front
            sx, sy = self.step_at
            yf = -d / 2 + 25.0
            self.slots = [(sx, sy + 18.0, 0.0), (-48.0, yf, 0.0), (48.0, yf + 2.0, 0.0)]
            self.pegs = pair(sx - 26.0, sy - 12.0) + pair(sx + 26.0, sy - 12.0)
        elif kind == "middle":
            self.slots = [(0.0, -d / 2 + 20.0, 0.0)]
            self.pegs = pair(*self.step_at)
        elif kind == "small":
            self.slots = [(0.0, -d / 2 + 22.0, 0.0)]
            self.pegs = pair(0.0, 12.0)
        else:                                                        # the pool: three slots for the swimmers
            self.slots = [(-28.0, 22.0, 0.0), (34.0, 0.0, 0.0), (-10.0, -26.0, 0.0)]
            self.pegs = []
        self.under = list(self.pegs) if kind != "big" else pair(*self.step_at)    # sockets underneath (stack on pegs)
        if kind == "small":
            self.under = pair(0.0, 0.0)

    def slot_z(self, x, y):
        """The height of the surface a slot is cut into (the step's top or the low level)."""
        if self.step is not None and not (self.step.offset(-2.5, ROUND) ^ C(x, y, 0.5)).is_empty():
            return self.top
        return self.h

    def solids(self):
        """[(slot, solid)] standing as it prints (and as it is used)."""
        g = self.g
        if self.kind == "pool":
            body = slab(self.outline, self.h, soft=1.6, chamfer=0.8)
            ripples = makers.union(*[(self.outline.offset(-o, ROUND) - self.outline.offset(-o - 2.2, ROUND)) for o in (7.0, 16.0)])
            for x, y, t in self.slots:
                ripples = ripples - slot_cs(x, y, g, t).offset(3.0, ROUND)
            cut = prism(ripples, self.h - 0.8, self.h + 1)
            body = body - cut
            for x, y, t in self.slots:
                body = body - prism(slot_cs(x, y, g, t), self.h - SLOT_D, self.h + 1)
            body = body - sockets(self.under, g)
            return [(BLUE, body)]
        lo_sides, lo_cap, lo_top = level(self.outline, 0.0, LEDGE)
        sides, caps = lo_sides, lo_cap
        foot = prism(self.outline.offset(-0.8, ROUND), 0.0, 0.8)    # a chamfer where it meets the bed
        sides = (sides - prism(self.outline.offset(5, ROUND) - self.outline.offset(-0.8, ROUND), -1, 0.8)) + \
            (foot + makers.union_solids([prism(self.outline.offset(-0.8 + 0.8 * i / 3, ROUND), 0.8 * i / 3, 0.8 * (i + 1) / 3 + 0.01)
                                         for i in range(3)]))
        if self.step is not None:
            st_sides, st_cap, st_top = level(self.step, LEDGE - 0.01, STEP + 0.01, lean=2.0)
            rings = 3 if self.kind == "big" else 1                         # ice ripples round the step, clear of the pegs
            ring = makers.union(*[st_top.offset(-5.0 - 7.0 * k, ROUND) - st_top.offset(-7.0 - 7.0 * k, ROUND) for k in range(rings)])
            ring = ring - makers.union(*[C(x, y, PEG_R + 3.0) for x, y in self.pegs]) \
                - makers.union(*[slot_cs(x, y, self.g, t).offset(4.0, ROUND) for x, y, t in self.slots])
            caps = caps + st_cap - prism(ring, self.top - 0.8, self.top + 1)
            sides = sides + st_sides
        top_z = self.top
        caps = caps + pegs(self.pegs, top_z - 0.01)
        for x, y, t in self.slots:
            z = self.slot_z(x, y)
            cut = prism(slot_cs(x, y, self.g, t), z - SLOT_D, z + 5)
            sides, caps = sides - cut, caps - cut
        cut = sockets(self.under, self.g)
        sides, caps = sides - cut, caps - cut
        return [(BLUE, sides - caps), (WHITE, caps)]


def snow_block(g):
    w, d, h = BLOCK
    cs = makers.rounded_rect(w, d, 6.0)
    body = slab(cs, h, soft=2.4, chamfer=0.8)
    body = body + pegs(pair(0, 0), h - 0.01) - sockets(pair(0, 0), g)
    return [(WHITE, body)]


def mound(g):
    w, d, h = MOUND
    cs = pebble(w, d, seed=21, facets=18)
    body = makers.soft_extrude(cs, h, 0.0, 7.0, finish=False)
    body = body - (prism(cs.offset(2, ROUND), -1, 0.8) - makers.union_solids(
        [prism(cs.offset(-0.8 + 0.8 * i / 3, ROUND), 0.8 * i / 3 - 0.01, 0.8 * (i + 1) / 3 + 0.01) for i in range(3)]))
    body = body - prism(slot_cs(0, 0, g), h - SLOT_D, h + 1) - sockets(pair(0, 0), g)
    return [(WHITE, body)]


def plank(L, g):
    cs = makers.rounded_rect(L, PLANK_W, 10.0)
    body = slab(cs, PLANK_T, soft=1.4, chamfer=0.6)
    holes = [(sx * (L / 2 - 14.0 - k * PITCH), 0.0) for sx in (-1, 1) for k in (0, 1)]
    lines = CS()
    xs = [x for x, _ in holes]
    inner0, inner1 = min(x for x in xs if x > 0) - PEG_R - 8, max(x for x in xs if x < 0) + PEG_R + 8
    n = max(1, int((inner0 - inner1) / 16.0))
    for k in range(1, n):
        x = inner1 + (inner0 - inner1) * k / n
        lines = lines + R(x - 0.8, -PLANK_W / 2 + 4.0, x + 0.8, PLANK_W / 2 - 4.0, 0.8)
    body = body - prism(lines, PLANK_T - 0.8, PLANK_T + 1)
    r = PEG_R + g
    for x, y in holes:
        body = body - M.cylinder(PLANK_T + 2, r, r, 48).translate((x, y, -1)) \
            - M.cylinder(0.8, r + 0.8, r, 48).translate((x, y, -0.01)) - M.cylinder(0.8, r, r + 0.8, 48).translate((x, y, PLANK_T - 0.79))
    return [(WOOD, body)], holes


def number_tile(n, g):
    w, d, h = TILE
    cs = makers.rounded_rect(w, d, 7.0)
    lo = slab(cs, h - CAP + 0.01, soft=0.0, chamfer=0.8)
    hi = makers.soft_extrude(cs, CAP, h - CAP, 1.6)
    txt = fit_in(words(str(n), 24.0), w - 12, d - 12)
    if n in (6, 9):                                                 # (a bar under 6 and 9, so they can't be mixed up)
        b = txt.bounds()
        txt = txt.translate((0, 2.5)) + R(b[0] + 3, b[1] - 4.0, b[2] - 3, b[1] - 1.6, 1.2)
    num = prism(txt, h - INLAY, h + 1)
    cut = sockets(pair(0, 0), g)
    return [(BLUE, lo - cut), (WHITE, hi - num - cut), (DARK, hi ^ num)]


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def build_parts(s, fit):
    """Every part as it prints: {name: ([(slot, solid)], qty)} in order, and the floes' layouts."""
    th = THEMES[s["theme"]]
    out = {}
    floes = {}
    order = ["big", "middle", "small"]
    nf = int(s["floes"])
    for k in range(nf):
        kind = order[k % 3]
        floes.setdefault(kind, Floe(kind, fit))
    for kind in order:
        q = len([k for k in range(nf) if order[k % 3] == kind])
        if q:
            out[f"{kind.capitalize() if kind != 'big' else 'Big'} {th['floe']}"] = (floes[kind].solids(), q, ("floe", kind))
    if int(s["pools"]):
        floes["pool"] = Floe("pool", fit)
        out[th["pool"].capitalize()] = (floes["pool"].solids(), int(s["pools"]), ("floe", "pool"))
    npl = int(s["planks"])
    for k, L in enumerate(PLANKS):
        q = len([j for j in range(npl) if j % 3 == k])
        if q:
            out[f"{th['plank'].capitalize()} ({L:g} mm)"] = (plank(L, fit)[0], q, ("plank", L))
    if int(s["blocks"]):
        out[th["block"].capitalize()] = (snow_block(fit), int(s["blocks"]), ("block", None))
    if int(s["mounds"]):
        out[th["mound"].capitalize()] = (mound(fit), int(s["mounds"]), ("mound", None))
    if s["numbers"] != "none":
        for n in range(1, int(s["numbers"]) + 1):
            out[f"Number {n}"] = (number_tile(n, fit), 1, ("number", n))
    if s["animals"]:
        for kind in th["animals"]:
            out[ANIMALS[kind][0]] = (animal(kind)[0], 1, ("animal", kind))
    if int(s["fish"]):
        out[ANIMALS["fish"][0]] = (animal("fish", s["fish_size"] == "little")[0], int(s["fish"]), ("animal", "fish"))
    return out, floes


def scene(parts, floes, s, fit):
    """The picture: the floes laid out as a little world, a plank bridge between the big and the middle floe, snow blocks
    on the pegs, animals in their slots, the number tiles in a row in front. [(slot, solid, name)]"""
    th = THEMES[s["theme"]]
    shown = []

    def put(name, dx, dy, dz=0.0, turn=0.0):
        for sl, sol in parts[name][0]:
            shown.append((sl, sol.rotate((0, 0, turn)).translate((dx, dy, dz)), name))

    names = {v[2]: k for k, v in parts.items()}
    spots = []                                                     # (x, y, z, turn) free slots in the world
    pegs_at = []                                                   # (x, y, z) peg pairs in the world
    places = {"big": (0.0, 0.0), "middle": (175.0, 10.0), "small": (-150.0, -30.0), "pool": (165.0, -125.0)}
    if "big" in floes and "middle" in floes:                       # (the middle floe just where the long plank reaches)
        big, mid = floes["big"], floes["middle"]
        ax, ay = (big.pegs[2][0] + big.pegs[3][0]) / 2, big.pegs[2][1]
        span = PLANKS[-1] - 2 * 14.0 - PITCH
        places["middle"] = (ax + span - mid.step_at[0], ay - mid.step_at[1])
    for kind, (px, py) in places.items():
        key = ("floe", kind)
        if key not in names:
            continue
        f = floes[kind]
        put(names[key], px, py)
        spots += [(px + x, py + y, f.slot_z(x, y), t) for x, y, t in f.slots]
        pegs_at += [((px + a[0] + px + b[0]) / 2, (py + a[1] + py + b[1]) / 2, f.top) for a, b in zip(f.pegs[::2], f.pegs[1::2])]
    # a plank bridge from the big floe's right pegs to the middle floe's
    bridge = names.get(("plank", PLANKS[-1]))
    if bridge and ("floe", "big") in names and ("floe", "middle") in names:
        big, mid = floes["big"], floes["middle"]
        a = ((big.pegs[2][0] + big.pegs[3][0]) / 2, big.pegs[2][1])
        b = (places["middle"][0] + mid.step_at[0], places["middle"][1] + mid.step_at[1])
        put(bridge, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, big.top)
        pegs_at = [p for p in pegs_at if math.hypot(p[0] - a[0], p[1] - a[1]) > 1 and math.hypot(p[0] - b[0], p[1] - b[1]) > 1]
    # snow blocks: a tower of two on the first free pegs, the rest in a row behind
    blk = names.get(("block", None))
    nb = int(s["blocks"]) if blk else 0
    if nb and pegs_at:
        x, y, z = pegs_at.pop(0)
        for k in range(min(2, nb)):
            put(blk, x, y, z + k * BLOCK[2])
        nb -= min(2, nb)
    if nb and pegs_at:
        x, y, z = pegs_at.pop(0)
        put(blk, x, y, z)
        nb -= 1
    for k in range(nb):
        put(blk, -95.0 + (k % 4) * 56.0, 112.0 + (k // 4) * 40.0)
    # the animals in the free slots (the swimmers in the pool's slots first)
    swim = [n for n in ("orca", "fish") if ("animal", n) in names]
    pool_spots = [sp for sp in spots if floes.get("pool") and sp[2] == floes["pool"].h]
    land_spots = [sp for sp in spots if sp not in pool_spots]
    walkers = [n for n in th["animals"] if n not in swim and ("animal", n) in names]
    mound_name = names.get(("mound", None))
    extra = []
    for k in range(int(s["mounds"]) if mound_name else 0):
        x, y = -165.0 - 82.0 * (k // 2), 62.0 + 64.0 * (k % 2)
        put(mound_name, x, y)
        extra.append((x, y, MOUND[2], 0.0))
    land_spots += extra
    for n in walkers:
        if not land_spots:
            break
        x, y, z, t = land_spots.pop(0)
        for sl, sol in parts[names[("animal", n)]][0]:
            shown.append((sl, stand_up(sol, x, y, z, t), names[("animal", n)]))
    fish_left = int(s["fish"]) if ("animal", "fish") in names else 0
    for n in swim:
        count = 1 if n == "orca" else fish_left
        for _ in range(count):
            spot = pool_spots.pop(0) if pool_spots else (land_spots.pop(0) if land_spots else None)
            if spot is None:
                break
            x, y, z, t = spot
            for sl, sol in parts[names[("animal", n)]][0]:
                shown.append((sl, stand_up(sol, x, y, z, t), names[("animal", n)]))
            if n == "fish":
                fish_left -= 1
    for k in range(fish_left):                                     # (any more fish lie on the table)
        for sl, sol in parts[names[("animal", "fish")]][0]:
            shown.append((sl, sol.translate((20.0 + 52.0 * k, -200.0, 0)), names[("animal", "fish")]))
    # the number tiles in a row in front
    nums = [k for k, v in parts.items() if v[2][0] == "number"]
    for k, key in enumerate(nums):
        row, col = divmod(k, 5)
        put(key, -205.0 + col * (TILE[0] + 6), -112.0 - row * (TILE[1] + 6))
    # planks not used as the bridge lie beside the floes
    used = {n for _, _, n in shown}
    y = 150.0
    for key, v in parts.items():
        if v[2][0] == "plank" and key not in used:
            put(key, 120.0, y)
            y += PLANK_W + 8
    return shown


def play_set(s, output, folder=None, bed=None):
    from . import calibrate, checks, project, repair
    made = makers.Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    theme_id = s["theme"] if s["theme"] in THEMES else next(iter(THEMES))
    s = dict(s, theme=theme_id)
    th = THEMES[theme_id]
    parts, floes = build_parts(s, fit)

    items = []
    for name, (pp, qty, _) in parts.items():
        pp = [(sl, sol) for sl, sol in pp if not sol.is_empty()]
        items.append({"id": name, "solids": [M.batch_boolean([p[1] for p in pp], manifold3d.OpType.Add)], "qty": qty,
                      "colored": pp})
    if not items:
        made.warnings.append("Choose at least one piece to make.")
        return made
    packed = project.pack(items, bed)
    made.plates = []
    for k, pl in enumerate(packed):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    made.preview = scene(parts, floes, s, fit)
    made.view = 0.62
    made.palette = list(th["palette"])

    # the small-parts size check, on every kind of piece
    small = []
    for name, (pp, qty, _) in parts.items():
        whole = M.batch_boolean([p[1] for p in pp], manifold3d.OpType.Add)
        r = checks.fits_cylinder(repair.from_manifold(whole)[0])
        if r["fits"]:
            small.append(name.lower())
    if small:
        made.warnings.append(f"Size check: the {', '.join(sorted(set(small)))} fit the small-parts cylinder "
                             f"({checks.SMALL_ACROSS:g} mm across), the size used to judge choking hazards for children "
                             "under 3. Choose chunky ones for little ones. (A size check only, not a safety test.)")
    else:
        made.notes.append(f"Every piece is bigger than the small-parts size check ({checks.SMALL_ACROSS:g} mm across). "
                          "(A size check only, not a safety test: always watch little ones at play.)")
    n_pieces = sum(q for _, q, _ in parts.values())
    made.notes.append(f"An {th['name'].lower()} building play set for ages 3 to 6: {n_pieces} chunky pieces to build a little "
                      "world with. Animals stand in the slots, snow blocks stack on the round pegs, the plank bridges drop over "
                      "the pegs of two floes, and a floe can sit up on snow-block pillars (or on the small floe).")
    made.notes.append("Colours: " + "; ".join(f"filament {k + 1} {nm}" for k, nm in enumerate(th["names"])) + ". Four colours in all.")
    made.notes.append("How it prints, no supports: every piece flat on its biggest face, as it comes. The animals lie on their "
                      "side; the colours go right through them, so both sides look the same. The floes change from blue to "
                      f"white {CAP:g} mm below each top.")
    made.notes.append(f"The slots and the pegs use your {fit:g} mm push fit, so an animal stands firmly in its slot and blocks "
                      "stay put when stacked. If a fit is too tight, sand the tab a little; if too loose, measure your push fit "
                      "again under Calibrate.")
    if any(p.get("too_big") for p in packed):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed.")
    return made


def _join():
    makers.TEMPLATES["play_set"] = {
        "title": "Building play set", "group": GROUP, "outputs": ["3d"], "build": play_set,
        "about": "A chunky building play set for ages 3 to 6: stepped ice floes, plank bridges, snow blocks, number tiles and "
                 "flat animals (a polar bear, a penguin, a seal, an arctic fox, an orca and fish) that stand up in slots. "
                 "Blocks stack on round pegs. Everything prints flat with no supports, in four colours.",
        "fields": [F("theme", "Theme", "choice", "arctic", options={k: t["name"] for k, t in THEMES.items()}),
                   F("floes", "Ice floes (big, middle, small, ...)", "number", 3, min=0, max=6, step=1),
                   F("pools", "Water pools", "number", 1, min=0, max=3, step=1),
                   F("planks", "Plank bridges", "number", 3, min=0, max=9, step=1),
                   F("blocks", "Snow blocks", "number", 6, min=0, max=16, step=1),
                   F("mounds", "Snow mounds (an animal stands anywhere)", "number", 2, min=0, max=6, step=1),
                   CHOICE("numbers", "Number tiles", "10", NUMBERS),
                   CHECK("animals", "The animals", True),
                   F("fish", "Fish", "number", 3, min=0, max=8, step=1),
                   when(CHOICE("fish_size", "Fish size", "chunky", FISH), fish=[str(k) for k in range(1, 9)])]}


_join()
