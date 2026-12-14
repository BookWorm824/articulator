"""Stacking tower play set (Build list 39): a tower a child builds up and takes down, for ages about 3 to 7.

  floors    flat floors (round or square) that are also balconies: a low raised ring on top that the room above drops
            over, with a doorstep in the doorway (the key: a room only goes on with its doorway at the doorstep), a
            groove underneath that drops over the lip of the room below, and peg holes round the edge for the railings.
            The bottom floor is the widest.
  rooms     open-fronted wall sections: a big pointed doorway (a hand and a figure go in), three windows cut through with
            pointed tops, door and window frames in a second colour that go right through the wall, and a lip round the
            top with a gap at the front (the key for the floor above: it only goes on one way round, so every doorway
            faces the front).
  roof      the hero of each theme: a leafy apple-tree crown, a lighthouse lantern with a cap, a turret top with
            battlements and a cone. It sits on the top room exactly as a floor does.
  railings  fence sections that plug into the peg holes (two pegs each): printed upside down, the top rail on the bed.
  topping   snow or blossom printed into the roof in a fifth colour (print a second roof to change the season).

Themes: THEMES (each = its own wall shape, windows, roof, signature shape and colours). Every push fit comes from your
measured fit and never scales. Everything prints with no supports. The brief: research/tower-set-art-direction.md.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, MM, F, extrude, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
ADD = manifold3d.OpType.Add
GROUP = "Dollhouses and toys"

# filament slots
WALL, ROOF, FLOOR, ACCENT, TOP = 1, 2, 3, 4, 5

# sizes (mm); the fits never scale
FT = 6.0                  # a floor's thickness
WT = 4.0                  # a room's wall
SH = 1.6                  # the shoulder outside the lip that the floor above rests on
LH = 3.0                  # the lip round a room's top (and the groove is this plus 0.4 deep)
RW, RH = 3.0, 3.0         # the raised ring on a floor: how wide, how tall
BAL = 28.0                # how far a floor stands out beyond its room all round (the balcony)
BASE_EXTRA = 16.0         # the bottom floor stands out this much more (on its diameter)
SMALLEST = 70.0           # no room is narrower than this
LINTEL = 14.0             # wall above the doorway
FRAME = 3.0               # the door frame's width; windows get 2.4
EAVE = 12.0               # how far a roof stands out beyond the top room
INSET = 6.0               # the railing's middle line, in from a floor's edge
RAIL_W = 7.0              # a railing's width
RAIL_T = 4.0              # the top rail's thickness
RAIL_H = 18.0             # a railing's height above the floor
PEG_D, PEG_L = 6.0, 5.0   # the railing pegs (the holes are this plus twice your push fit)
MIN_CHORD = 75.0          # a railing section is at least this long, end to end (bigger than the small-parts cylinder)
FAR = 400.0

SHAPES = {"round": "Round", "square": "Square"}
TOPPINGS = {"none": "None", "snow": "Snow on the roof", "blossom": "Blossom on the roof"}
SNOW_ONLY = {"none": "None", "snow": "Snow on the roof"}
BLOSSOM_FOR = ("treehouse",)          # blossom reads clearly on the leafy crown; on a cone or a cap it looked like spots
TOP_COLOURS = {"none": "#FFFFFF", "snow": "#FFFFFF", "blossom": "#F29CB8"}
TOP_NAMES = {"snow": "snow white", "blossom": "blossom pink"}

THEMES = {
    "treehouse": {
        "name": "Tree house", "shrink": 4.0, "taper": False, "door": "arch", "window": "leaf", "texture": "bark",
        "frame": ACCENT, "rail": FLOOR, "railing": "fence", "roof": "crown", "floor": "planks",
        "palette": ["#8B5E3C", "#5DA449", "#EBD3A2", "#D8483A"],
        "names": ["bark brown", "leaf green", "pale wood", "apple red"],
        "room": "trunk room", "roof_name": "leafy crown", "signature": "the leaf",
    },
    "lighthouse": {
        "name": "Lighthouse", "shrink": 8.0, "taper": True, "door": "arch", "window": "arch", "texture": "band",
        "frame": FLOOR, "rail": WALL, "railing": "fence", "roof": "lantern", "floor": "ring",
        "palette": ["#F6F2E7", "#D6402E", "#34495E", "#F8CB45"],
        "names": ["lighthouse white", "signal red", "slate blue", "lamp yellow"],
        "room": "tower room", "roof_name": "lantern", "signature": "the red stripe",
    },
    "castle": {
        "name": "Castle tower", "shrink": 4.0, "taper": False, "door": "arch", "window": "slit", "texture": "stone",
        "frame": FLOOR, "rail": WALL, "railing": "battlement", "roof": "turret", "floor": "flags",
        "palette": ["#BDB7AA", "#4C72A8", "#7E776B", "#E5B53B"],
        "names": ["castle stone", "roof blue", "dark stone", "gold"],
        "room": "tower room", "roof_name": "turret top", "signature": "the battlement",
    },
}


# ----------------------------------------------------------------------------
# Flat shapes
# ----------------------------------------------------------------------------
def C(cx, cy, r, n=64):
    return CS.circle(r, n).translate((cx, cy))


def R(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def plan(shape, d):
    """A floor or wall outline `d` across: a circle, or a square with soft corners."""
    if shape == "square":
        return makers.rounded_rect(d, d, 0.14 * d)
    return CS.circle(d / 2, 128)


def frustum(shape, d0, d1, z0, z1):
    """The plan outline `d0` across at z0 narrowing (or widening) evenly to `d1` across at z1."""
    k = d1 / d0
    return plan(shape, d0).extrude(z1 - z0, scale_top=(k, k)).translate((0, 0, z0))


def prism(cs, z0, z1):
    return extrude(cs, z1 - z0, z0)


def slab(cs, h, soft=1.2, chamfer=0.8):
    """A flat shape `h` tall on the bed: a 45 degree chamfer at the bottom, rounded over at the top."""
    k = 4
    base = makers.union_solids([extrude(cs.offset(-(chamfer - chamfer * i / k), ROUND), chamfer / k + 0.01, chamfer * i / k)
                                for i in range(k)])
    return base + makers.soft_extrude(cs, h - chamfer, chamfer, soft)


def plate(shape, d, h, chamfer):
    """A flat plate `d` across and `h` thick on the bed, its bottom edge cut back at 45 degrees."""
    return frustum(shape, d - 2 * chamfer, d, 0.0, chamfer) + prism(plan(shape, d), chamfer - 0.01, h)


def arch(w, h):
    """A doorway or window standing on y = 0: straight sides, round shoulders and a pointed top whose sides lean at
    45 degrees (it prints with no supports)."""
    r = w / 2
    cy = max(r, h - r * math.sqrt(2))
    tip = C(0, cy + r * math.sqrt(2) - 0.5 * math.sqrt(2), 0.5, 16)
    return R(-r, 0, r, cy) + CS.batch_hull([C(0, cy, r, 96), tip])


def lancet(w, h):
    """A tall pointed arch (two arcs that meet at a point steeper than 45 degrees), standing on y = 0."""
    rho = 2.0 * w
    rise = math.sqrt(rho * rho - (rho - w / 2) ** 2)
    spring = max(0.0, h - rise)
    top = (C(-(rho - w / 2), spring, rho, 256) ^ C(rho - w / 2, spring, rho, 256)) ^ R(-w, spring - 0.01, w, spring + rise + 1)
    return R(-w / 2, 0, w / 2, spring) + top


def leaf(w):
    """A leaf (a drop with a pointed top), its bottom on y = 0."""
    r = w / 2
    return CS.batch_hull([C(0, r, r, 96), C(0, r + r * math.sqrt(2) - 0.5 * math.sqrt(2), 0.5, 16)])


def door_shape(kind, w, h):
    return lancet(w, h) if kind == "lancet" else arch(w, h)


def window_shape(kind, w):
    """(the window's outline standing on y = 0, how tall it is)"""
    if kind == "leaf":
        return leaf(w), w / 2 * (1 + math.sqrt(2))
    if kind == "slit":
        sw = max(8.0, 0.45 * w)
        return lancet(sw, 3.2 * sw), 3.2 * sw
    return arch(0.8 * w, 1.35 * w), 1.35 * w


def thru(profile, z0, towards):
    """A flat outline (x across, y up) pushed through the wall on the side that faces `towards` degrees (-90 = front)."""
    return profile.extrude(FAR).rotate((90, 0, 0)).translate((0, 0, z0)).rotate((0, 0, towards + 90.0))


def spots(shape, d, pitch):
    """Evenly spaced places round the plan outline `d` across: [(x, y, the way out in degrees)]."""
    if shape == "square":
        side = d * (1 - 2 * 0.14)
        m = max(1, int(round(side / pitch)))
        out = []
        for q in range(4):
            for k in range(m):
                t = (k + 0.5) / m * side - side / 2
                a = math.radians(90.0 * q)
                out.append((d / 2 * math.cos(a) - t * math.sin(a), d / 2 * math.sin(a) + t * math.cos(a), 90.0 * q))
        return out
    n = max(3, int(round(math.pi * d / pitch)))
    return [(d / 2 * math.cos(2 * math.pi * k / n), d / 2 * math.sin(2 * math.pi * k / n), 360.0 * k / n) for k in range(n)]


def lobed(shape, d, pitch):
    """The plan outline with round leafy lobes all the way round, `d` across at the lobes' tips."""
    b = pitch * 0.62
    core = plan(shape, d - 2 * b)
    cs = makers.union(core, *[C(x, y, b, 48) for x, y, _ in spots(shape, d - 2 * b, pitch)])
    return cs.offset(1.5, ROUND).offset(-1.5, ROUND)


def wavy(r0, seed=0.0):
    """A wobbly round outline about `r0` in radius (where the snow ends)."""
    pts = []
    for k in range(120):
        a = 2 * math.pi * k / 120
        r = r0 * (1 + 0.13 * math.sin(5 * a + seed) + 0.07 * math.sin(9 * a + 1.3 + seed))
        pts.append((r * math.cos(a), r * math.sin(a)))
    return makers.poly(pts)


# ----------------------------------------------------------------------------
# The tower's sizes
# ----------------------------------------------------------------------------
class Tower:
    """Every size of the tower, worked out from the choices. Level k (0 = bottom): floor k, then room k on it."""

    def __init__(self, s, fit):
        self.theme_id = s["theme"] if s["theme"] in THEMES else next(iter(THEMES))
        self.th = th = THEMES[self.theme_id]
        self.shape = s["shape"] if s["shape"] in SHAPES else "round"
        self.n = n = int(min(5, max(2, round(float(s["levels"])))))
        self.across = across = float(s["across"])
        self.fit = fit
        self.rails = bool(s["railings"])
        chosen = s["topping"] if self.theme_id in BLOSSOM_FOR else s["topping_snow"]      # (blossom only where it looks good)
        self.topping = chosen if chosen in TOPPINGS else "none"
        d1 = across - 2 * BAL - BASE_EXTRA
        self.shrink = min(th["shrink"], max(0.0, (d1 - SMALLEST) / max(n - 1, 1)))
        self.taper = self.shrink if th["taper"] else 0.0
        self.db = [d1 - k * self.shrink for k in range(n)]            # each room across at its bottom
        self.dt = [d - self.taper for d in self.db]                   # and at its top
        self.fd = [across] + [self.db[k] + 2 * BAL for k in range(1, n)]     # each floor across
        self.door_w = float(round(min(50.0, 0.5 * self.db[-1])))
        self.door_h = 1.6 * self.door_w
        self.h = self.door_h + LINTEL                                 # a room's height (without its lip)
        self.win_w = min(24.0, 0.42 * self.door_w + 3.0)
        self.pitch = self.h + FT                                      # from one floor to the next
        self.rd = self.dt[-1] + 2 * EAVE                              # the roof across

    def floor_z(self, k):
        return k * self.pitch

    def lip(self, k):
        """The lip round the top of room k (a flat outline): inside the shoulder, with a gap at the front (the key)."""
        d = self.dt[k]
        kw = 0.6 * self.door_w
        return plan(self.shape, d - 2 * SH) - plan(self.shape, d - 2 * WT) - R(-kw / 2, -FAR, kw / 2, 0)

    def groove(self, k):
        """What is cut underneath whatever sits on room k (the next floor, or the roof)."""
        cs = self.lip(k).offset(self.fit, ROUND)
        return prism(cs, -0.01, LH + 0.4) + prism(cs.offset(0.4, ROUND), -0.01, 0.4)

    def ring(self, k):
        """The raised ring on floor k that room k drops over, with the doorstep in the doorway (the key)."""
        inner = plan(self.shape, self.db[k] - 2 * WT).offset(-self.fit, ROUND)
        ring = inner - inner.offset(-RW, ROUND)
        w = self.door_w / 2 - self.fit
        step = (plan(self.shape, self.db[k]) - inner.offset(-RW, ROUND)) ^ R(-w, -FAR, w, 0)
        return ring + step

    def rail_plan(self, k):
        """The railing round floor k: (the middle line of one section as points, centred on the back; the turns in
        degrees that put a copy in each place)."""
        fd = self.fd[k]
        if self.shape == "square":
            y = fd / 2 - INSET
            half = fd / 2 - INSET - 12.0
            return [(x, y) for x in np.linspace(-half, half, 24)], [0.0, 90.0, -90.0]
        rr = fd / 2 - INSET
        gate = math.degrees(math.asin(min(0.95, (self.door_w / 2 + 12.0) / rr)))
        avail = 360.0 - 2 * gate
        between = math.degrees(12.0 / rr)                              # from one section's last peg to the next one's first
        n = 1
        for n in (4, 3, 2, 1):
            span = avail / n - between
            if 2 * rr * math.sin(math.radians(min(span, 180.0) / 2)) >= MIN_CHORD:
                break
        span = avail / n - between
        pts = [(rr * math.cos(math.radians(a)), rr * math.sin(math.radians(a))) for a in np.linspace(90 - span / 2, 90 + span / 2, 48)]
        turns = [(-90.0 + gate + avail / n * (i + 0.5)) - 90.0 for i in range(n)]
        return pts, turns

    def peg_holes(self, k):
        pts, turns = self.rail_plan(k)
        out = []
        for t in turns:
            c, s_ = math.cos(math.radians(t)), math.sin(math.radians(t))
            for x, y in (pts[0], pts[-1]):
                out.append((x * c - y * s_, x * s_ + y * c))
        return out


# ----------------------------------------------------------------------------
# The parts, each as it prints
# ----------------------------------------------------------------------------
def floor(t, k):
    """Floor k as it prints and is used: [(slot, solid)]."""
    cs = plan(t.shape, t.fd[k])
    body = slab(cs, FT, soft=1.5, chamfer=1.0)
    ring = t.ring(k)
    body = body + makers.soft_extrude(ring, RH + 0.01, FT - 0.01, 0.8)
    holes = t.peg_holes(k) if t.rails else []
    r = PEG_D / 2 + t.fit
    # a quiet pattern on the balcony (never under the room, the ring or the pegs)
    keep = cs.offset(-3.0, ROUND) - plan(t.shape, t.db[k]).offset(2.0, ROUND)
    if holes:
        keep = keep - makers.union(*[C(x, y, r + 2.5, 32) for x, y in holes])
    kind, lines = t.th["floor"], CS()
    if kind == "planks":
        lines = makers.union(*[R(-FAR, y - 0.6, FAR, y + 0.6) for y in np.arange(-t.fd[k] / 2 + 7.0, t.fd[k] / 2, 13.0)])
    elif kind == "flags":
        g = np.arange(-t.fd[k] / 2 + 9.0, t.fd[k] / 2, 21.0)
        lines = makers.union(*[R(-FAR, y - 0.6, FAR, y + 0.6) for y in g], *[R(x - 0.6, -FAR, x + 0.6, FAR) for x in g])
    elif kind == "ring":
        lines = cs.offset(-14.0, ROUND) - cs.offset(-15.4, ROUND)
    lines = lines ^ keep
    if not lines.is_empty():
        body = body - prism(lines, FT - 0.6, FT + 1)
    for x, y in holes:
        body = body - M.cylinder(FT + 2, r, r, 48).translate((x, y, -1)) \
            - M.cylinder(0.6, r + 0.6, r, 48).translate((x, y, -0.01)) - M.cylinder(0.6, r, r + 0.6, 48).translate((x, y, FT - 0.59))
    if k > 0:
        body = body - t.groove(k - 1)
    return [(FLOOR, body)]


def room(t, k):
    """Room k as it prints and is used (its doorway to the front, -y): [(slot, solid)]."""
    th, h, db, dt = t.th, t.h, t.db[k], t.dt[k]
    outer = frustum(t.shape, db, dt, 0, h)
    inner = frustum(t.shape, db - 2 * WT, dt - 2 * WT, -0.01, h + 0.01) + prism(plan(t.shape, db - 2 * WT), -1, RH + 0.6)
    body = outer - inner
    body = body + makers.soft_extrude(t.lip(k), LH + 0.01, h - 0.01, 0.6)
    door = door_shape(th["door"], t.door_w, t.door_h)
    win, win_h = window_shape(th["window"], t.win_w)
    win_z = min(0.44 * h, h - 9.0 - win_h)
    cuts = thru(door, -0.01, -90.0)
    frames = thru(door.offset(FRAME, ROUND) - door, -0.01, -90.0)
    for towards in (0.0, 90.0, 180.0):
        cuts = cuts + thru(win, win_z, towards)
        frames = frames + thru(win.offset(2.4, ROUND) - win, win_z, towards)
    body = body - cuts
    frame = body ^ frames
    body = body - frames
    out = []
    core = frustum(t.shape, db - 1.6, dt - 1.6, -1, h + 1)               # everything but the outside 0.8 mm
    clear = thru(door.offset(FRAME + 1.5, ROUND), -0.01, -90.0)
    for towards in (0.0, 90.0, 180.0):
        clear = clear + thru(win.offset(3.9, ROUND), win_z, towards)
    if th["texture"] == "bark":                                        # grooves up the trunk, uneven like bark
        rng = np.random.default_rng(11 + k)
        n = int(math.pi * db / 10.0)
        lines = []
        for i in range(n):
            a = 360.0 * (i + rng.uniform(-0.3, 0.3)) / n
            z0, z1 = rng.uniform(3.0, 0.3 * h), rng.uniform(0.62 * h, h - 3.0)
            if rng.uniform() < 0.3:
                z0, z1 = rng.uniform(3.0, 0.2 * h), rng.uniform(0.35 * h, 0.5 * h)
            lines.append(M.cube((FAR, 1.6, z1 - z0)).translate((0, -0.8, z0)).rotate((0, 0, a)))
        body = body - (M.batch_boolean(lines, ADD) - core - clear)
    elif th["texture"] == "stone":                                     # stone courses: V grooves, and joints between them
        g = 0.8
        rows = 4
        zs = [h * i / rows for i in range(1, rows)]
        cutters = []
        for z in zs:
            core = frustum(t.shape, db, db - 2 * g, z - g, z) + frustum(t.shape, db - 2 * g, db, z, z + g)
            cutters.append(prism(plan(t.shape, db + 2), z - g, z + g) - core)
        n = int(math.pi * db / 26.0)
        for row in range(rows):
            z0, z1 = h * row / rows + g, h * (row + 1) / rows - g
            for i in range(n):
                a = 360.0 * (i + 0.5 * (row % 2)) / n + 9.0
                cutters.append(M.cube((FAR, 1.4, z1 - z0)).translate((0, -0.7, z0)).rotate((0, 0, a)) - core)
        body = body - (M.batch_boolean(cutters, ADD) - clear)
    elif th["texture"] == "band":                                      # the red stripe round every level
        band = M.cube((FAR, FAR, 0.3 * h), True).translate((0, 0, 0.5 * h))
        out.append((ROOF, body ^ band))
        body = body - band
    out = [(WALL, body), (th["frame"], frame)] + out
    return [(sl, makers.drop_specks(sol, 0.05)) for sl, sol in out if not sol.is_empty()]


def finial(r):
    """A ball with a pointed underside (so it prints on a tip), its point at z = 0."""
    return M.batch_hull([M.sphere(r, 48).translate((0, 0, r * math.sqrt(2))), M.cylinder(0.2, 0.6, 0.6, 16)])


def surface_point(body, deg, z):
    """Where the outside of `body` is at height z, looking out from the middle towards `deg`: (x, y) or None."""
    cs = body.slice(z) ^ R(0, -0.4, FAR, 0.4).rotate(deg)
    if cs.is_empty():
        return None
    pts = np.vstack(cs.to_polygons())
    d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    r = float((pts @ d).max())
    return r * d[0], r * d[1]


def dots(body, places, r, pull=1.0, flower=False):
    """Round dots (apples) or five-petal flowers set into the surface of `body` at [(degrees, height)]."""
    out = []
    for deg, z in places:
        p = surface_point(body, deg, z)
        if p is None:
            continue
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
        c = np.array([p[0], p[1], z]) - pull * d
        if not flower:
            out.append(M.sphere(r, 32).translate(tuple(c)))
            continue
        t1, t2 = np.array([-d[1], d[0], 0.0]), np.array([0.0, 0.0, 1.0])
        for i in range(5):
            a = 2 * math.pi * i / 5 + 0.3
            out.append(M.sphere(r * 0.62, 24).translate(tuple(c + r * 0.72 * (math.cos(a) * t1 + math.sin(a) * t2))))
    return M.batch_boolean(out, ADD) if out else M()


def roof(t):
    """The roof as it prints and is used: ([(slot, solid)], how tall it is)."""
    th, shape, rd, dtop = t.th, t.shape, t.rd, t.dt[-1]
    kind = th["roof"]
    extra = []
    if kind == "crown":                                                # three puffy leafy tiers, apples set into them
        rd = rd + 10.0
        h1 = max(20.0, 0.2 * rd)
        tiers = [(rd, 17.0, h1, 0.0), (0.74 * rd, 15.0, h1, 18.0), (0.46 * rd, 13.0, 0.9 * h1, 40.0)]
        z, body, places = 0.0, M(), []
        for i, (d, pitch, hh, turn) in enumerate(tiers):
            cs = lobed(shape, d, pitch).rotate(turn)
            tier = makers.soft_extrude(cs, hh, z, hh * 0.62, steps=10, finish=False)
            if i == 0:
                tier = tier ^ (slab(cs, hh + 5, soft=0.0, chamfer=1.2))
            body = body + tier
            n = (7, 5, 3)[i]
            places += [(360.0 * j / n + 25.0 * i + 12.0, z + 0.42 * hh) for j in range(n)]
            z += hh - 1.5
        height = z + 1.5
        snow_r, snow_z = 0.3 * rd, 0.55 * h1
        apples = (None if t.topping == "blossom" else dots(body, places, 4.6))
        if apples is not None:
            extra.append((ACCENT, body ^ apples))
            body = body - apples
        flowers_at = places
    elif kind == "lantern":                                            # a gallery with a rim, the lamp, and a cap
        rim = plan(shape, rd) - plan(shape, rd - 6.0)
        base = plate(shape, rd, FT, 2.0) + makers.soft_extrude(rim, 5.0, FT - 0.01, 1.0)
        ld = dtop - 10.0
        lh = min(46.0, max(28.0, 0.42 * ld))
        z0, z1 = FT - 0.01, FT + lh
        lamp = frustum(shape, ld, ld, z0, z1)
        bars = []
        for x, y, a in spots(shape, ld, max(16.0, math.pi * ld / 8.0) if shape == "round" else ld * 0.36):
            bars.append(M.cube((6.0, 3.2, lh + 1), True).rotate((0, 0, a)).translate((x, y, (z0 + z1) / 2)))
        frame = M.batch_boolean(bars, ADD) + prism(plan(shape, ld + 2), z0, z0 + 4.0) + prism(plan(shape, ld + 2), z1 - 4.0, z1 + 1)
        frame = frame ^ (lamp - frustum(shape, ld - 3.2, ld - 3.2, z0 - 1, z1 + 2))
        cd = ld + 8.0
        ch = 0.52 * cd
        cap = frustum(shape, ld, cd, z1 - 0.01, z1 + 4.0) + frustum(shape, cd, 7.0, z1 + 3.99, z1 + 4.0 + ch)
        tip = finial(5.5).translate((0, 0, z1 + 4.0 + ch - 2.0))
        body = cap + tip
        extra += [(FLOOR, base + frame), (ACCENT, lamp - frame)]
        height = z1 + 4.0 + ch - 2.0 + 5.5 * (1 + math.sqrt(2))
        snow_r, snow_z = 0.33 * cd, z1 + 4.0
        flowers_at = []
    else:                                                              # the turret: battlements round a cone
        rd = rd + 4.0
        base = plate(shape, rd, FT + 2.0, 3.0)
        z0 = FT + 2.0
        wall = plan(shape, rd) - plan(shape, rd - 2 * 5.0)
        gaps = makers.union(*[R(-8.0, -4.0, 8.0, 4.0).rotate(a).translate((x, y)) for x, y, a in spots(shape, rd - 5.0, 19.0)])
        merlons = (wall - gaps).offset(-0.8, ROUND).offset(0.8, ROUND)
        stone = base + prism(wall, z0 - 0.01, z0 + 4.0) + makers.soft_extrude(merlons, 7.0, z0 + 3.99, 1.0)
        cd = rd - 2 * 5.0 - 2 * 7.0
        ch = 0.95 * cd
        body = frustum(shape, cd, cd, z0 - 0.01, z0 + 3.0) + frustum(shape, cd, 6.0, z0 + 2.99, z0 + 3.0 + ch)
        gold = finial(6.0).translate((0, 0, z0 + 3.0 + ch - 2.0))
        extra += [(WALL, stone), (ACCENT, gold - body)]
        height = z0 + 3.0 + ch - 2.0 + 6.0 * (1 + math.sqrt(2))
        snow_r, snow_z = 0.3 * cd, z0 + 3.0
        flowers_at = []
    parts = [(ROOF, body)] + extra
    # the topping, printed into the roof's main colour
    if t.topping == "snow":
        cut = prism(wavy(snow_r, seed=1.0), snow_z, height + 5)
        parts = [(ROOF, body - cut), (TOP, body ^ cut)] + extra
    elif t.topping == "blossom":
        cut = dots(body, flowers_at, 6.0, pull=0.6, flower=True)
        parts = [(ROOF, body - cut), (TOP, body ^ cut)] + extra
    # underneath: the groove for the top room's lip, and a hollow with a pointed roof of its own (less plastic)
    whole = M.batch_boolean([p for _, p in parts], ADD)
    under = t.groove(t.n - 1)
    hd = dtop - 2 * WT - 8.0
    for k in (1.0, 0.85, 0.7, 0.55, 0.4):
        hh = 0.5 * hd * k
        probe = frustum(shape, hd * k + 8.0, 8.0, 0.0, hh + 4.0)
        if (probe - whole).volume() < 0.5:
            under = under + frustum(shape, hd * k, 0.6, -0.01, hh)
            break
    parts = [(sl, makers.drop_specks(sol - under, 0.05)) for sl, sol in parts]
    return [(sl, sol) for sl, sol in parts if not sol.is_empty()], height


def railing(t, k):
    """One railing section for floor k as it prints: upside down, its top rail on the bed and its two pegs pointing up.
    [(slot, solid)]"""
    pts, _ = t.rail_plan(k)
    pts = np.array(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(along[-1])

    def at(s):
        return float(np.interp(s, along, pts[:, 0])), float(np.interp(s, along, pts[:, 1]))

    def tangent(s):
        a, b = at(max(0.0, s - 0.5)), at(min(total, s + 0.5))
        return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    slot = t.th["rail"]
    ends = [at(0.0), at(total)]
    if t.th["railing"] == "battlement":
        w = 6.0
        strip = makers.union(*[CS.batch_hull([C(*pts[i], w / 2, 24), C(*pts[i + 1], w / 2, 24)]) for i in range(len(pts) - 1)])
        n = max(2, int(round((total + 7.0) / 17.0)))                    # merlons, with a 7 mm gap between each two
        ml = (total + w - (n - 1) * 7.0) / n
        gaps = [R(-3.5, -w, 3.5, w).rotate(tangent(s)).translate(at(s))
                for s in [-w / 2 + (i + 1) * ml + (i + 0.5) * 7.0 for i in range(n - 1)]]
        merlons = (strip - makers.union(*gaps)).offset(-0.8, ROUND).offset(0.8, ROUND)
        body = slab(merlons, 7.0, soft=0.0, chamfer=0.6) + prism(strip, 6.99, RAIL_H)
    else:
        w = RAIL_W
        strip = makers.union(*[CS.batch_hull([C(*pts[i], w / 2, 24), C(*pts[i + 1], w / 2, 24)]) for i in range(len(pts) - 1)])
        n = max(1, int(round(total / 14.0)))
        posts = makers.union(*[C(*at(total * i / n), 2.5, 24) for i in range(1, n)], *[C(x, y, w / 2, 32) for x, y in ends])
        body = slab(strip, RAIL_T, soft=0.0, chamfer=0.8) + prism(posts, RAIL_T - 0.01, RAIL_H)
    r = PEG_D / 2
    peg = M.cylinder(PEG_L - 0.8 + 0.01, r, r, 48).translate((0, 0, -0.01)) + M.cylinder(0.8, r, r - 0.8, 48).translate((0, 0, PEG_L - 0.8))
    for x, y in ends:
        body = body + peg.translate((x, y, RAIL_H))
    return [(slot, body)]


def stand_rail(sol, z, turn):
    """A railing section (as it prints) put in its place: turned over, its pegs into the floor whose top is at z."""
    return sol.rotate((0, 180, 0)).translate((0, 0, RAIL_H + z)).rotate((0, 0, turn))


# ----------------------------------------------------------------------------
# All the parts, and the tower built
# ----------------------------------------------------------------------------
def build_parts(t):
    """Every part as it prints: {name: {"colored": [(slot, solid)], "qty", "kind", "level"}} from the bottom up, and
    the roof's height."""
    out = {}
    for k in range(t.n):
        out[f"Floor {k + 1}" + (" (the base)" if k == 0 else "")] = {"colored": floor(t, k), "qty": 1, "kind": "floor", "level": k}
    for k in range(t.n):
        out[f"Room {k + 1}"] = {"colored": room(t, k), "qty": 1, "kind": "room", "level": k}
    pp, roof_h = roof(t)
    out["Roof"] = {"colored": pp, "qty": 1, "kind": "roof", "level": t.n}
    if t.rails:
        for k in range(t.n):
            out[f"Railing for floor {k + 1}"] = {"colored": railing(t, k), "qty": len(t.rail_plan(k)[1]), "kind": "rail", "level": k}
    return out, roof_h


def whole(colored):
    return M.batch_boolean([sol for _, sol in colored], ADD)


def placed(t, parts, lifted=0):
    """Every piece where it goes in the built tower: [(name, [(slot, solid)])]. With `lifted`, that many of the top
    levels (the last one with the roof on) stand on the table beside the tower instead."""
    out = []
    keep = t.n - lifted
    side = (t.across / 2 + t.fd[-1] / 2 + 26.0, -0.12 * t.across)

    def move(k, kind):
        """Where the bottom of level k's floor is."""
        if k < keep or (k == keep and kind in ("floor", "rail")):       # (the floor under a lifted room stays on the tower)
            return 0.0, 0.0, t.floor_z(k)
        return side[0], side[1], (k - keep) * t.pitch - FT
    for name, p in parts.items():
        k, kind = p["level"], p["kind"]
        if kind == "roof":
            x, y, z = move(t.n - 1, "room")
            out.append((name, [(sl, sol.translate((x, y, z + FT + t.h))) for sl, sol in p["colored"]]))
        elif kind == "floor":
            x, y, z = move(k, kind)
            out.append((name, [(sl, sol.translate((x, y, z))) for sl, sol in p["colored"]]))
        elif kind == "room":
            x, y, z = move(k, kind)
            out.append((name, [(sl, sol.translate((x, y, z + FT))) for sl, sol in p["colored"]]))
        else:
            x, y, z = move(k, kind)
            for turn in t.rail_plan(k)[1]:
                out.append((name, [(sl, stand_rail(sol, z + FT, turn).translate((x, y, 0))) for sl, sol in p["colored"]]))
    return out


PLATES = (("floor", "Floors"), ("room", "Rooms"), ("roof", "Roof"), ("rail", "Railings"))


def tower_set(s, output, folder=None, bed=None):
    from . import bedfit, calibrate, checks, project, repair
    made = makers.Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])                    # your push fit: never scaled
    t = Tower(s, fit)
    th = t.th
    parts, roof_h = build_parts(t)

    # plates: floors together, rooms together, the roof, the railings
    made.plates, too_big = [], []
    lim = (bed[0] - bedfit.EDGE, bed[1] - bedfit.EDGE)
    for kind, title in PLATES:
        items = [{"id": name, "solids": [whole(p["colored"])], "qty": p["qty"], "colored": p["colored"]}
                 for name, p in parts.items() if p["kind"] == kind]
        if not items:
            continue
        packed = project.pack(items, bed)
        for j, pl in enumerate(packed):
            objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
            made.plates.append({"id": f"{kind}{j + 1}", "title": title if len(packed) == 1 else f"{title} {j + 1}", "objects": objs})
    for name, p in parts.items():
        b = whole(p["colored"]).bounding_box()
        w, d, tall = b[3] - b[0], b[4] - b[1], b[5] - b[2]
        if min(w, d) > min(lim) or max(w, d) > max(lim) or tall > bed[2]:
            too_big.append(f"{name.lower()} ({w:.0f} x {d:.0f} x {tall:.0f} mm)")
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.preview = [(sl, sol, name) for name, pp in placed(t, parts, lifted=1) for sl, sol in pp]
    made.view = 0.8
    made.palette = list(th["palette"]) + [TOP_COLOURS[t.topping]]

    # what to say
    if too_big:
        made.warnings.append(f"Too big for your printer's {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm bed: {', '.join(too_big)}. "
                             "Choose a smaller size across.")
    small = []
    for name, p in parts.items():
        if checks.fits_cylinder(repair.from_manifold(whole(p["colored"]))[0])["fits"]:
            small.append(name.lower())
    if small:
        made.warnings.append(f"Size check: the {', '.join(small)} fit the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across), "
                             "the size used to judge choking hazards for children under 3. Leave the railings off for little "
                             "ones. (A size check only, not a safety test.)")
    else:
        made.notes.append(f"Every piece is bigger than the small-parts size check ({checks.SMALL_ACROSS:g} mm across)"
                          + (", the railing sections too" if t.rails else "")
                          + ". (A size check only, not a safety test: always watch little ones at play.)")
    built = t.n * t.pitch + roof_h
    n_pieces = sum(p["qty"] for p in parts.values())
    made.notes.append(f"A {th['name'].lower()} to build up and take down, for children about 3 to 7: {t.n} floors, {t.n} open-fronted "
                      f"rooms and the {th['roof_name']} ({n_pieces} pieces"
                      + (", railings included" if t.rails else "") + f"). Built, it stands {built / 10:.0f} cm tall on a "
                      f"{t.across / 10:.0f} cm base, and every level is a little smaller than the one below.")
    made.notes.append(f"How it goes together: a floor, then a room, then a floor, and the roof on top. Each room drops over the low "
                      "ring on its floor with its doorway at the doorstep, and each floor (and the roof) drops over the lip of the "
                      "room below. The doorstep and the gap in the lip are the keys: a level only goes on one way round, so every "
                      f"doorway faces the front. The fits use your {fit:g} mm push fit: they hold a level in place but lift apart easily.")
    made.notes.append(f"The doorways are {t.door_w / 10:.1f} cm wide and {t.door_h / 10:.1f} cm tall: room for a hand, and for figures up to "
                      f"about {max(3.0, (t.door_h - 5) / 10):.1f} cm tall. The balconies are {BAL / 10:.1f} cm deep.")
    if t.rails:
        made.notes.append(f"Railings: each section plugs into two peg holes on a floor's edge (the front is left open as a gate). "
                          f"Each floor has its own sections: they are named by floor on the Railings plate. They print upside down, "
                          "the top rail on the bed.")
    names = list(th["names"]) + ([TOP_NAMES[t.topping]] if t.topping != "none" else [])
    made.notes.append("Colours: " + "; ".join(f"filament {i + 1} {nm}" for i, nm in enumerate(names))
                      + f". Each level carries {th['signature']}, the theme's own shape."
                      + (" The topping is printed into the roof, and the roof prints on its own plate, so no plate needs more than "
                         "four colours. To change the season, print a second roof and swap it." if t.topping != "none" else ""))
    made.notes.append("How it prints, no supports: floors, rooms and the roof the way up they stand; the door and window tops are "
                      "pointed so nothing hangs. The frames round the door and windows go right through the wall in their colour. "
                      "Plates: " + ", ".join(pl["title"].lower() for pl in made.plates) + ".")
    if built > 2.6 * t.across:
        made.notes.append("This one is tall for its base: build it on the floor, not on a table edge. Fewer levels or a bigger size "
                          "across make it steadier.")
    return made


def _join():
    makers.TEMPLATES["tower_set"] = {
        "title": "Stacking tower play set", "group": GROUP, "outputs": ["3d"], "build": tower_set, "needs_folder": True,
        "about": "A tower to build up and take down, for children about 3 to 7: floors and open-fronted rooms that stack one on "
                 "another, as many levels as you like, with a roof on top and railings that plug in. A tree house, a lighthouse "
                 "or a castle tower. Each level only goes on one way round. Prints with no supports.",
        "fields": [CHOICE("theme", "Theme", "treehouse", {k: v["name"] for k, v in THEMES.items()}),
                   F("levels", "Levels (rooms)", "number", 3, min=2, max=5, step=1),
                   CHOICE("shape", "Shape", "round", SHAPES),
                   MM("across", "Size across (the bottom floor)", 180, 150, 230, step=5),
                   CHECK("railings", "Railings that plug in round every floor", True),
                   when(CHOICE("topping", "Seasonal topping", "none", TOPPINGS), theme=list(BLOSSOM_FOR)),
                   when(CHOICE("topping_snow", "Seasonal topping", "none", SNOW_ONLY), theme=[k for k in THEMES if k not in BLOSSOM_FOR])]}


_join()
