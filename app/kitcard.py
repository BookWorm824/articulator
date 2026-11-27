"""Kit card maker: a little themed house that comes off the printer as one flat card of parts in a frame
(research/ideas-from-reels.md, Build list 1; numbers from research/toy-building-tutorials.md, 21 November 2026).

You snap the parts out of the frame and slot them together, no glue: two gables and two side walls stand in slots in the
base, the side walls' end tabs go through slots in the gables, the two roof panels drop onto tabs on the gables' sloped
edges, a chimney stands in a slot in the roof, and two little stand-up extras (trees, mushrooms, cacti...) and a tag with
your words stand in the base. Windows and a motif are cut right through, so a battery tea light under the house (it drops
over one, through the hole in the base) shines out of them.

Every part prints flat with its outside face up, in the base colour, with raised details in a second colour (roof
texture, edge trim, window frames) and a third, accent colour for a few small things (the door, the words on the tag).

Parts are 1.8 mm thick (nine 0.2 mm layers) and slots are the part's thickness plus 0.1 mm each side; the frame stands a
different height from the parts so it reads as a frame; the gates are thin (0.6 mm) and narrow to 0.8 mm where they meet
a part, so the parts twist off cleanly. Gaps never grow with the size of the house.
The looks (themes, colours, shapes) were written by ChatGPT as art director: kitcard_styles.json.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import manifold3d
import numpy as np

from . import makers, text2d
from .makers import CHECK, CHOICE, FONT, MM, SLOT, F, Made

M = manifold3d.Manifold
CS = manifold3d.CrossSection
MITER = manifold3d.JoinType.Miter
ROUND = manifold3d.JoinType.Round
GROUP = "Dollhouses and toys"

UP = 0.4                       # raised details stand this far up (two layers)
LINE = 0.8                     # raised lines are this wide (two nozzle widths)
EDGE = 0.5                     # raised details keep this far in from a part's edges
FRAME_W, FRAME_H = 3.0, 2.4    # the card's frame: this wide and this tall (a different height from the parts)
BAR_W = 2.4                    # bars across the card, between rows of parts
LABEL_H = 8.0                  # the frame's bottom bar, with the kit's name on it
GAP = 3.5                      # air between a part and a bar
GATE_W, GATE_NECK, GATE_T, GATE_IN = 1.2, 0.8, 0.6, 0.3
LIGHT_D = 39.5                 # the hole in the base: drops over a battery tea light (about 38 mm across)
FITS = {"snug": (0.075, "Snug (0.075 mm a side)"), "standard": (0.1, "Standard (0.1 mm a side)"),
        "loose": (0.15, "Loose (0.15 mm a side)")}
SIZES = {"small": (1.0, "Small: about 9 cm across the base"), "medium": (1.2, "Medium: about 11 cm"),
         "large": (1.45, "Large: about 13 cm (needs a big printer)")}
STYLES_FILE = Path(__file__).with_name("kitcard_styles.json")


def styles() -> list:
    try:
        return json.loads(STYLES_FILE.read_text(encoding="utf-8"))["looks"]
    except (OSError, ValueError, KeyError):
        return [{"id": "plain", "name": "Plain House", "theme": "", "for": "", "why": "",
                 "base": {"name": "White", "hex": "#F2F2EE"}, "detail": {"name": "Blue", "hex": "#2A5BD7"},
                 "accent": {"name": "Red", "hex": "#C8102E"}, "roof": "tiles", "edge_trim": "scallops", "windows": "square_cross",
                 "motif": "heart", "extras": "pine_trees", "door": "arched", "tag_text": "Hello"}]


def style(key):
    return next((st for st in styles() if st["id"] == key), styles()[0])


def choose(s, key, look):
    return look[key] if s.get(key, "style") == "style" else s[key]


# ----------------------------------------------------------------------------
# Flat shapes
# ----------------------------------------------------------------------------
U = makers.union
poly = makers.poly


def rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def circle(cx, cy, r, n=40):
    return CS.circle(r, n).translate((cx, cy))


def stroke(pts, w):
    """A line through the points, w wide, with round ends."""
    r = w / 2
    dots = [CS.circle(r, 16).translate((float(x), float(y))) for x, y in pts]
    if len(dots) == 1:
        return dots[0]
    return U(*[CS.batch_hull([a, b]) for a, b in zip(dots, dots[1:])])


def soft(cs, r):
    """Round the corners off a shape."""
    return cs.offset(-r, ROUND).offset(r, ROUND, circular_segments=32) if not cs.is_empty() else cs


def biggest(cs):
    parts = cs.decompose()
    return max(parts, key=lambda p: p.area()) if len(parts) > 1 else cs


def along(pts, step):
    """Points every `step` mm along a line through `pts`, with the way the line runs there."""
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-9:
            continue
        dx, dy = (x1 - x0) / L, (y1 - y0) / L
        n = max(1, int(L // step))
        first = (L - (n - 1) * step) / 2 if n > 1 else L / 2
        for i in range(n):
            d = first + i * step
            out.append((x0 + dx * d, y0 + dy * d, dx, dy))
    return out


def motif(kind, size):
    """One of the little motifs, `size` mm tall, centred on (0, 0). Cut right through a gable, light shows through it."""
    if kind == "snowflake":
        cs = makers._snowflake()
    elif kind == "star":
        cs = makers.star(1.0, 1.0, 5, 0.48)
    elif kind == "heart":
        cs = makers.heart(1.0, 0.9)
    elif kind == "paw":
        cs = makers._paw()
    elif kind == "sun":
        rays = [poly([(0.31 * math.cos(a - 0.2), 0.31 * math.sin(a - 0.2)), (0.5 * math.cos(a), 0.5 * math.sin(a)),
                      (0.31 * math.cos(a + 0.2), 0.31 * math.sin(a + 0.2))]) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8]
        cs = U(CS.circle(0.25, 48), *rays)
    elif kind == "leaf":
        blade = CS.circle(0.6, 64).translate((0.33, 0)) ^ CS.circle(0.6, 64).translate((-0.33, 0))
        cs = (blade - CS.square((0.07, 1.4), True)).rotate(-28)
    elif kind == "shell":
        wedges = []
        for a in np.linspace(35, 145, 5):
            pts = [(0.1 * math.cos(math.radians(a)), 0.1 * math.sin(math.radians(a)))]
            pts += [(0.62 * math.cos(math.radians(b)), 0.62 * math.sin(math.radians(b))) for b in np.linspace(a - 10, a + 10, 6)]
            wedges.append(soft(poly(pts), 0.03))
        cs = U(*wedges)
    else:
        return CS()
    cs = makers.centred(cs)
    _, h = makers.size_of(cs)
    return cs.scale((size / h, size / h))


def window(kind, cx, cy, w, h, bar):
    """A window: the panes cut through (bars left in the part between them), and its raised frame and sill."""
    if kind == "round":
        d = min(w, h)
        outer = circle(cx, cy, d / 2, 48)
        bars = U(rect(cx - bar / 2, cy - d, cx + bar / 2, cy + d), rect(cx - d, cy - bar / 2, cx + d, cy + bar / 2))
        w = h = d
    elif kind == "arched":
        spring = cy + h / 2 - w / 2
        outer = U(rect(cx - w / 2, cy - h / 2, cx + w / 2, spring), circle(cx, spring, w / 2, 48) ^ rect(cx - w, spring - 0.01, cx + w, spring + w))
        bars = U(rect(cx - bar / 2, cy - h, cx + bar / 2, cy + h), rect(cx - w, spring - bar / 2, cx + w, spring + bar / 2))
    elif kind == "star":
        outer = makers.star(1.0, 1.0, 5, 0.5)
        sw, sh = makers.size_of(outer)
        outer = makers.centred(outer).scale((min(w, h) / sh, min(w, h) / sh)).translate((cx, cy))
        bars = CS()
    else:                                                    # square, four panes
        outer = rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        bars = U(rect(cx - bar / 2, cy - h, cx + bar / 2, cy + h), rect(cx - w, cy - bar / 2, cx + w, cy + bar / 2))
    panes = outer - bars
    frame = outer.offset(1.5, ROUND if kind in ("round", "star") else MITER) - outer.offset(0.25, MITER)
    sill = soft(rect(cx - w / 2 - 2.0, cy - h / 2 - 2.6, cx + w / 2 + 2.0, cy - h / 2 - 1.0), 0.3) if kind != "star" else CS()
    return panes, U(frame, sill)


def hang(path, kind, k, longest=1.0):
    """A decorated edge hanging below a line: icicle drips, scallops or a zigzag."""
    if kind == "drips":
        drops = []
        lens = [1.6, 3.4, 2.2, 4.2, 1.8, 2.8]
        for n, (x, y, dx, dy) in enumerate(along(path, 2.6 * k)):
            L = lens[n % len(lens)] * k * longest
            drops.append(CS.batch_hull([CS.circle(0.8 * k, 20).translate((x, y + 0.3)), CS.circle(0.6 * k, 20).translate((x, y - L))]))
        return U(*drops)
    if kind == "scallops":
        return U(*[CS.circle(1.3 * k, 28).translate((x, y)) for x, y, _, _ in along(path, 2.6 * k)])
    if kind == "zigzag":
        teeth = []
        step = 2.8 * k
        for x, y, dx, dy in along(path, step):
            a = (x - dx * step / 2, y - dy * step / 2)
            b = (x + dx * step / 2, y + dy * step / 2)
            teeth.append(poly([(a[0] - dx * 0.05, a[1] - dy * 0.05 + 0.2), (b[0] + dx * 0.05, b[1] + dy * 0.05 + 0.2), (x, y - 2.0 * k)]))
        return U(*teeth)
    return CS()


def roof_texture(kind, Lr, Sv, k, seed=3):
    """The pattern on a roof panel (u along the house, v up the slope from the eave)."""
    out = []
    if kind == "tiles":
        rh, tw = 4.4 * k, 5.2 * k
        v, j = rh, 0
        while v < Sv - 1.0:
            out.append(rect(0, v - LINE / 2, Lr, v + LINE / 2))
            off = (j % 2) * tw / 2
            for u in np.arange(off, Lr, tw):
                out.append(rect(u - LINE / 2, v - rh, u + LINE / 2, v))
            v += rh
            j += 1
    elif kind == "scallops":
        r = 2.4 * k
        rh = 3.6 * k
        j = 0
        v = rh
        while v < Sv - 0.5:
            ring = CS.circle(r + LINE / 2, 40) - CS.circle(r - LINE / 2, 40)
            arc = ring ^ rect(-r - 1, -r - 1, r + 1, 0)
            off = (j % 2) * r
            for u in np.arange(off - r, Lr + r, 2 * r):
                out.append(arc.translate((u, v)))
            v += rh
            j += 1
    elif kind == "thatch":
        rng = random.Random(seed)
        rh = 3.8 * k
        v = rh
        while v < Sv + rh:
            for u in np.arange(0.6, Lr, 1.8):
                top = v - rng.uniform(0.0, 0.5) * k
                L = rh * rng.uniform(0.7, 1.0)
                lean = rng.uniform(-0.5, 0.5)
                out.append(stroke([(u, top), (u + lean, top - L)], 0.7))
            v += rh
    elif kind == "planks":
        pw = 5.6 * k
        for u in np.arange(pw, Lr - 0.5, pw):
            out.append(rect(u - LINE / 2, 0, u + LINE / 2, Sv))
        for u in np.arange(pw / 2, Lr, pw):
            out += [circle(u, 2.0 * k, 0.55, 16), circle(u, Sv - 2.2 * k, 0.55, 16)]
    elif kind == "snow":
        v0 = Sv * 0.5
        top = [(u, v0 + 1.3 * k * math.sin(u / (3.2 * k))) for u in np.linspace(-1, Lr + 1, 60)]
        out.append(poly(top + [(Lr + 1, Sv + 2), (-1, Sv + 2)]))
        drops = [CS.batch_hull([CS.circle(0.9 * k, 20).translate((u, y + 0.5)), CS.circle(0.7 * k, 20).translate((u, y - L * k))])
                 for (u, y), L in zip(top[3::6], [2.5, 4.5, 3.0, 5.5, 2.0, 4.0, 3.5, 5.0, 2.8, 4.4])]
        out += drops
        eave = [(u, 1.8 * k + 0.6 * k * math.sin(u / (2.1 * k))) for u in np.linspace(-1, Lr + 1, 50)]
        out.append(poly([(-1, -1), (Lr + 1, -1)] + eave[::-1]))
        rng = random.Random(seed)
        for _ in range(int(Lr * Sv / 120)):
            out.append(circle(rng.uniform(2, Lr - 2), rng.uniform(4 * k, v0 - 5 * k), 0.6, 14))
    return U(*out)


def extra(kind, h, k):
    """A little stand-up extra, h mm tall, standing on a mound at y = 0 and centred on x = 0: its outline, raised details."""
    w = 0.46 * h
    mound = CS.circle(1.0, 64).scale((0.44 * w, 0.1 * h)) ^ rect(-w, 0, w, h)
    det = []
    if kind == "pine_trees":
        tiers = []
        for i in range(3):
            yb = 0.13 * h + i * 0.25 * h
            tw = w * (1 - 0.22 * i)
            tiers.append(soft(poly([(-tw / 2, yb), (tw / 2, yb), (0, yb + 0.42 * h if i < 2 else h)]), 0.5))
            det.append(hang([(-tw / 2 + 1.2, yb + 1.2), (tw / 2 - 1.2, yb + 1.2)], "drips", k * 0.75) + rect(-tw / 2 + 1, yb + 0.6, tw / 2 - 1, yb + 1.6))
        body = U(*tiers, rect(-0.09 * w, 0, 0.09 * w, 0.2 * h), mound)
    elif kind == "acacia_trees":
        canopy = U(*[CS.circle(1.0, 48).scale((rx * w, ry * h)).translate((x * w, y * h)) for x, y, rx, ry in
                     ((-0.36, 0.84, 0.26, 0.07), (-0.1, 0.88, 0.3, 0.08), (0.18, 0.87, 0.3, 0.075), (0.4, 0.83, 0.22, 0.06))])
        canopy = soft(U(canopy, rect(-0.6 * w, 0.8 * h, 0.6 * w, 0.85 * h)), 0.8)
        trunk = U(stroke([(0, 0.05 * h), (0.03 * w, 0.42 * h), (-0.2 * w, 0.82 * h)], 0.14 * w),
                  stroke([(0.03 * w, 0.42 * h), (0.24 * w, 0.82 * h)], 0.11 * w),
                  stroke([(0.03 * w, 0.42 * h), (0.02 * w, 0.82 * h)], 0.09 * w))
        body = U(canopy, trunk, mound)
        det.append(rect(-0.56 * w, 0.8 * h + 0.6, 0.56 * w, 0.8 * h + 0.6 + LINE))
        for x, y in ((-0.42, 0.86), (-0.22, 0.9), (-0.02, 0.92), (0.2, 0.9), (0.38, 0.86), (-0.32, 0.83), (0.08, 0.86), (0.3, 0.83)):
            det.append(circle(x * w, y * h, 0.55, 14))
    elif kind == "palm_trees":
        pts = [(0.18 * w * (t ** 1.6), 0.05 * h + t * 0.68 * h) for t in np.linspace(0, 1, 9)]
        trunk = U(*[CS.batch_hull([CS.circle((0.1 - 0.035 * a) * w, 20).translate(p), CS.circle((0.1 - 0.035 * b) * w, 20).translate(q)])
                    for (a, p), (b, q) in zip(zip(np.linspace(0, 1, 9), pts), zip(np.linspace(0, 1, 9)[1:], pts[1:]))])
        top = pts[-1]
        fronds = []
        for ang, L in ((165, 0.62), (128, 0.6), (92, 0.42), (55, 0.6), (15, 0.62)):
            a = math.radians(ang)
            tip = (top[0] + L * w * math.cos(a), top[1] + L * w * math.sin(a) * 0.75 - (0.1 * h if ang in (165, 15) else 0))
            mid = ((top[0] + tip[0]) / 2 - 0.1 * w * math.sin(a), (top[1] + tip[1]) / 2 + 0.08 * w)
            fronds.append(soft(poly([top, mid, tip, ((top[0] + tip[0]) / 2, (top[1] + tip[1]) / 2)]).offset(0.45, ROUND), 0.2))
        nuts = [circle(top[0] + dx, top[1] - 0.05 * w, 0.07 * w, 20) for dx in (-0.07 * w, 0.07 * w)]
        body = U(trunk, *fronds, *nuts, mound)
        for t in np.linspace(0.15, 0.85, 6):
            x, y = 0.18 * w * (t ** 1.6), 0.05 * h + t * 0.68 * h
            det.append(rect(x - 0.06 * w, y - LINE / 2, x + 0.06 * w, y + LINE / 2))
    elif kind == "mushrooms":
        cap = CS.circle(1.0, 64).scale((0.5 * w, 0.42 * h)).translate((0, 0.56 * h)) ^ rect(-w, 0.56 * h, w, h)
        cap = soft(U(cap, CS.circle(1.0, 64).scale((0.5 * w, 0.06 * h)).translate((0, 0.56 * h))), 0.5)
        stem = soft(rect(-0.2 * w, 0, 0.2 * w, 0.6 * h), 1.0)
        body = U(cap, stem, mound)
        for x, y, r in ((-0.24 * w, 0.68 * h, 0.08 * w), (0.12 * w, 0.82 * h, 0.1 * w), (0.3 * w, 0.66 * h, 0.065 * w), (-0.06 * w, 0.66 * h, 0.05 * w)):
            det.append(circle(x, y, r, 24))
    else:                                                       # cacti
        col = soft(rect(-0.15 * w, 0.0, 0.15 * w, h), 0.15 * w - 0.01)
        left = U(stroke([(-0.12 * w, 0.4 * h), (-0.36 * w, 0.4 * h), (-0.36 * w, 0.68 * h)], 0.2 * w))
        right = U(stroke([(0.12 * w, 0.52 * h), (0.34 * w, 0.52 * h), (0.34 * w, 0.8 * h)], 0.18 * w))
        body = U(col, left, right, mound)
        det.append(stroke([(0, 0.12 * h), (0, 0.93 * h)], LINE))
        det.append(stroke([(-0.36 * w, 0.46 * h), (-0.36 * w, 0.66 * h)], LINE))
        det.append(stroke([(0.34 * w, 0.58 * h), (0.34 * w, 0.78 * h)], LINE))
    return body, U(*det)


# ----------------------------------------------------------------------------
# Parts and how they sit in the house
# ----------------------------------------------------------------------------
def mat(u, v, w, origin):
    """A 3 x 4 move: the part's own u, v, w directions (w = out of its outside face) and where its (0, 0, 0) goes."""
    return np.array([[u[0], v[0], w[0], origin[0]], [u[1], v[1], w[1], origin[1]], [u[2], v[2], w[2], origin[2]]], dtype=float)


def inverse(m):
    r, t = m[:, :3], m[:, 3]
    return np.hstack([r.T, (-r.T @ t).reshape(3, 1)])


class Part:
    def __init__(self, name, outline, body, M_, t, tabs=(), holes=None, detail=None, accent=None, stands_on=None):
        self.name = name
        self.outline = outline          # the whole part, tabs and all (before slots and windows are cut)
        self.body = body                # the part without its tabs: where raised details may go
        self.M = M_                     # where it sits in the house
        self.t = t
        self.tabs = list(tabs)          # [(tab shape, the name of the part it goes into)]
        self.holes = holes or CS()      # cut right through: windows, motifs, the light hole
        self.slots = CS()               # cut right through: where other parts' tabs go
        self.keep = CS()                # raised details stay off here (where other parts stand)
        self.detail = detail or CS()
        self.accent = accent or CS()

    def flat(self):
        return biggest(self.outline - self.holes - self.slots)

    def raised(self, cs):
        clear = U(self.slots.offset(0.6, MITER), self.holes.offset(0.2, MITER), self.keep)
        return (cs ^ self.body.offset(-EDGE, MITER)) - clear

    def solids(self):
        """(base, detail, accent) solids, lying flat with the outside face up."""
        base = makers.extrude(self.flat(), self.t)
        acc = self.raised(self.accent)
        det = self.raised(self.detail) - acc
        return base, makers.extrude(det, UP, self.t), makers.extrude(acc, UP, self.t)


def slices_in(solid, z_list):
    cuts = [solid.slice(float(z)) for z in z_list]
    cuts = [c for c in cuts if not c.is_empty() and c.area() > 1e-4]
    return CS.batch_hull(cuts) if cuts else CS()


class House:
    def __init__(self, s, look):
        self.k = k = SIZES[s["size"]][0]
        self.c = FITS[s["fit"]][0]
        self.t = round(float(s["part_t"]) / 0.2) * 0.2
        self.tb = self.t + 0.6                       # the base is a little thicker
        self.td = self.tb - 0.2                      # bottom tabs stop just short of the base's underside
        self.W, self.H, self.Dp = 56.0 * k, 36.0 * k, 46.0 * k
        self.e = 2.6                                 # side walls stand this far in from the gables' edges
        self.S = self.W / 2 * math.sqrt(2)           # slope length, eave to ridge
        self.ov, self.ov_end = 4.0 * k, 3.0 * k      # roof overhang at the eaves and past the gables
        self.mL = self.mR = 0.3 * self.W
        self.mF, self.mB = 13.0 * k, 4.0
        self.look = look
        self.s = s

    def pentagon(self):
        W, H = self.W, self.H
        return poly([(0, 0), (W, 0), (W, H), (W / 2, H + W / 2), (0, H)])


def build(s, look):
    """Every part, in place, with its slots cut. Returns (house, parts)."""
    z = House(s, look)
    k, c, t, W, H, Dp, e = z.k, z.c, z.t, z.W, z.H, z.Dp, z.e
    r2 = math.sqrt(2)
    roof_kind = choose(s, "roof", look)
    trim = choose(s, "edge_trim", look)
    win = choose(s, "windows", look)
    mot = choose(s, "motif", look)
    door_kind = choose(s, "door", look)
    extras = choose(s, "extras", look)
    parts = {}

    # gables: front (with the door) and back, both with a motif cut through near the top
    pent = z.pentagon()
    d = 2.4 * k * r2
    band = pent - pent.translate((0, -d))
    edge = U(band, hang([(0, H - d), (W / 2, H + W / 2 - d), (W, H - d)], trim, k, 0.6)) if trim != "none" else CS()
    L = 9.0 * k
    s_tab = z.S * 0.45
    roof_tabs = []
    for corner, dd, nn, dst in (((0, H), (1 / r2, 1 / r2), (-1 / r2, 1 / r2), "Roof, left"),
                                ((W, H), (-1 / r2, 1 / r2), (1 / r2, 1 / r2), "Roof, right")):
        P = lambda sv, wv: (corner[0] + sv * dd[0] + wv * nn[0], corner[1] + sv * dd[1] + wv * nn[1])       # noqa: E731
        roof_tabs.append((poly([P(s_tab - L / 2, -0.4), P(s_tab + L / 2, -0.4), P(s_tab + L / 2, t), P(s_tab - L / 2, t)]), dst))
    bottom = [(rect(0.12 * W, -z.td, 0.12 * W + 7 * k, 0.3), "Base"), (rect(0.88 * W - 7 * k, -z.td, 0.88 * W, 0.3), "Base")]
    inradius = (W * r2 - W) / 2
    gable_motif = motif(mot, 0.25 * W).translate((W / 2, H + inradius * 0.86))
    ww, wh = 0.18 * W, 0.33 * H
    front_win = [window(win, W / 2 + sx * 0.29 * W, 0.56 * H, ww, wh, 1.2 * min(k, 1.2)) for sx in (-1, 1)]
    dw, dh = 0.25 * W, 0.56 * H
    if door_kind == "round":
        door = circle(W / 2, dh - dw * 0.55, dw * 0.6, 48) ^ rect(0, 0, W, H)
        door = U(door, rect(W / 2 - dw * 0.6, 0, W / 2 + dw * 0.6, dh - dw * 0.55))
    elif door_kind == "square":
        door = rect(W / 2 - dw / 2, 0, W / 2 + dw / 2, dh)
    else:
        door = U(rect(W / 2 - dw / 2, 0, W / 2 + dw / 2, dh - dw / 2), circle(W / 2, dh - dw / 2, dw / 2, 48) ^ rect(0, dh - dw / 2 - 0.01, W, H))
    door_b = door.bounds()
    knob = circle(door_b[2] - 2.0 * k, dh * 0.45, 0.9 * k, 20)
    door_frame = (door.offset(1.4, ROUND) - door.offset(0.0, MITER)) - rect(-1, -5, W + 1, 0.8)
    planks = U(*[rect(x - 0.3, 1.0, x + 0.3, door_b[3] - 1.5) for x in np.linspace(door_b[0], door_b[2], 5)[1:-1]])
    gable_tabs = bottom + roof_tabs
    outline = U(pent, *[tb for tb, _ in gable_tabs])
    front = Part("Front gable", outline, pent, mat((1, 0, 0), (0, 0, 1), (0, -1, 0), (0, t, 0)), t, gable_tabs,
                 holes=U(gable_motif, *[p for p, _ in front_win]),
                 detail=U(edge, *[f for _, f in front_win], door_frame, knob, planks.offset(0.0) ^ door.offset(-1.0, MITER)),
                 accent=door - knob.offset(0.3, ROUND) - planks)
    back_win = [window(win, W / 2 + sx * 0.25 * W, 0.5 * H, ww, wh * 1.15, 1.2 * min(k, 1.2)) for sx in (-1, 1)]
    swap = {"Roof, left": "Roof, right", "Roof, right": "Roof, left"}       # seen from behind, left and right change places
    back_tabs = [(tb, swap.get(dst, dst)) for tb, dst in gable_tabs]
    back = Part("Back gable", outline, pent, mat((-1, 0, 0), (0, 0, 1), (0, 1, 0), (W, Dp - t, 0)), t, back_tabs,
                holes=U(gable_motif, *[p for p, _ in back_win]), detail=U(edge, *[f for _, f in back_win]))
    parts[front.name], parts[back.name] = front, back

    # side walls: between the gables, with end tabs through them
    Lb = Dp - 2 * t - 2 * c
    wall = rect(0, 0, Lb, H)
    ends = []
    for v0, v1 in ((0.2 * H, 0.45 * H), (0.6 * H, 0.85 * H)):
        ends += [rect(-(t + c), v0, 0.3, v1), rect(Lb - 0.3, v0, Lb + t + c, v1)]
    wall_bottom = [rect(0.25 * Lb - 3.5 * k, -z.td, 0.25 * Lb + 3.5 * k, 0.3), rect(0.75 * Lb - 3.5 * k, -z.td, 0.75 * Lb + 3.5 * k, 0.3)]
    eave = rect(-1, H - 2.0 * k, Lb + 1, H)
    eave = U(eave, hang([(0, H - 2.0 * k), (Lb, H - 2.0 * k)], trim, k)) if trim != "none" else CS()
    side_panes, side_frame = window(win, Lb / 2, 0.5 * H, 0.26 * Lb, 0.38 * H, 1.2 * min(k, 1.2))
    for name, M_, gable_of in (("Side wall, left", mat((0, -1, 0), (0, 0, 1), (-1, 0, 0), (e + t, Dp - t - c, 0)), ("Back gable", "Front gable")),
                               ("Side wall, right", mat((0, 1, 0), (0, 0, 1), (1, 0, 0), (W - e - t, t + c, 0)), ("Front gable", "Back gable"))):
        tabs = []
        for n, tb in enumerate(ends):
            tabs.append((tb, gable_of[n % 2]))
        tabs += [(tb, "Base") for tb in wall_bottom]
        parts[name] = Part(name, U(wall, *ends, *wall_bottom), wall, M_, t, tabs, holes=side_panes, detail=U(eave, side_frame))

    # roof panels: lying on the gables' sloped edges; the left one runs past the ridge to cover the right one's top edge
    Lr = Dp + 2 * z.ov_end
    a = 1 / r2
    apex_z = H
    for name, Sv, M_ in (("Roof, left", z.ov + z.S + t,
                          mat((0, -1, 0), (a, 0, a), (-a, 0, a), (0 - z.ov * a, Dp + z.ov_end, apex_z - z.ov * a))),
                         ("Roof, right", z.ov + z.S - c,
                          mat((0, 1, 0), (-a, 0, a), (a, 0, a), (W + z.ov * a, -z.ov_end, apex_z - z.ov * a)))):
        panel = soft(rect(0, 0, Lr, Sv), 0.4)
        tex = roof_texture(roof_kind, Lr, Sv, k)
        if name == "Roof, left" and roof_kind != "snow":
            tex = U(tex, rect(0, Sv - 2.6 * k, Lr, Sv))
        parts[name] = Part(name, panel, panel, M_, t, detail=tex)

    # chimney: standing on the right roof, with a tab down through a slot
    if s["chimney"]:
        cw = 0.17 * W
        X0 = W / 2 + 0.16 * W
        Yc = Dp * 0.58
        outer = W + H + t * r2              # the roof's outside face, as X + Z
        inner = W + H                       # its underside
        vb = lambda u: outer - X0 - u       # noqa: E731
        vi = lambda u: inner - X0 - u       # noqa: E731
        top = vb(0) + 0.32 * H
        stack = poly([(0, vb(0) + 0.05), (0, top), (cw, top), (cw, vb(cw) + 0.05)])
        cap = rect(-1.0 * k, top - 2.4 * k, cw + 1.0 * k, top)
        body = U(stack, cap)
        ta, tbb = cw / 2 - 2.2 * k, cw / 2 + 2.2 * k
        tab = poly([(ta, vb(ta) + 0.4), (tbb, vb(tbb) + 0.4), (tbb, vi(tbb) - 1.0), (ta, vi(ta) - 1.0)])
        bricks = []
        for n, v in enumerate(np.arange(vb(0) - 0.5, top - 2.4 * k, 2.4 * k)):
            bricks.append(rect(-1, v - LINE / 2 + 0.2, cw + 1, v + LINE / 2 + 0.2))
            for u in np.arange((n % 2) * 2.4 * k, cw, 4.8 * k):
                bricks.append(rect(u - 0.3, v, u + 0.3, v + 2.4 * k))
        cap_det = cap.offset(-0.0)
        parts["Chimney"] = Part("Chimney", U(body, tab), body, mat((1, 0, 0), (0, 0, 1), (0, -1, 0), (X0, Yc + t, 0)), t,
                                [(tab, "Roof, right")], detail=U(cap_det, U(*bricks) - cap))

    # extras: one each side of the house
    eh = 0.88 * H
    ebody, edet = extra(extras, eh, k)
    eb = ebody.bounds()
    reach = z.mL * 0.5 + e - 1.2                     # keep clear of the side walls
    if max(-eb[0], eb[2]) > reach:
        f = reach / max(-eb[0], eb[2])
        ebody, edet = ebody.scale((f, 1.0)), edet.scale((f, 1.0))
    etab = rect(-2.2 * k, -z.td, 2.2 * k, 0.3)
    for name, X, Y in (("Extra, left", -z.mL * 0.5, Dp * 0.22), ("Extra, right", W + z.mR * 0.5, Dp * 0.45)):
        parts[name] = Part(name, U(ebody, etab), ebody, mat((1, 0, 0), (0, 0, 1), (0, -1, 0), (X, Y + t, 0)), t,
                           [(etab, "Base")], detail=edet)

    # the tag: standing at the front, with your words in the accent colour
    words = (s.get("tag_text") or "").strip() or look.get("tag_text", "")
    tw, th = 0.84 * W, max(9.0, 0.25 * H)
    tag = soft(rect(-tw / 2, 0, tw / 2, th), 1.6)
    ttabs = [rect(-0.3 * tw - 2.2 * k, -z.td, -0.3 * tw + 2.2 * k, 0.3), rect(0.3 * tw - 2.2 * k, -z.td, 0.3 * tw + 2.2 * k, 0.3)]
    ms = th * 0.46
    mark = motif(mot if mot != "snowflake" else "star", ms)
    text, marks = CS(), CS()
    z.letter = 0.0
    if words:
        txt = text2d.text_shape(words, s["font"], 5.0)
        if not txt.is_empty():
            tw_, th_ = makers.size_of(txt)
            for with_marks in (True, False):          # little motifs each end, if the words still come out big enough
                room = tw - 2 * ((ms + 2.6) if with_marks else 0) - 9.0
                sc = min(room / tw_, (th - 4.6) / th_)
                if not with_marks or 5.0 * sc >= 3.6:
                    break
            z.letter = 5.0 * sc
            text = makers.centred(txt).scale((sc, sc)).translate((0, th / 2))
            if with_marks:
                marks = U(mark.translate((-tw / 2 + ms / 2 + 2.4, th / 2)), mark.translate((tw / 2 - ms / 2 - 2.4, th / 2)))
    else:
        marks = U(mark.translate((-ms, th / 2)), mark.translate((0, th / 2)), mark.translate((ms, th / 2)))
    border = tag.offset(-1.0, ROUND) - tag.offset(-1.8, ROUND)
    parts["Tag"] = Part("Tag", U(tag, *ttabs), tag, mat((1, 0, 0), (0, 0, 1), (0, -1, 0), (W / 2, -z.mF + 3.4 + t, 0)), t,
                        [(tb, "Base") for tb in ttabs], detail=border, accent=U(text, marks))
    z.words = words

    # the base: slots for everything, and the hole for a tea light
    base_cs = soft(rect(-z.mL, -z.mF, W + z.mR, Dp + z.mB), 4.0 * k)
    ring = base_cs.offset(-1.4, ROUND) - base_cs.offset(-2.6, ROUND)
    inside_x, inside_y = W - 2 * e - 2 * t, Dp - 2 * t
    z.light = bool(s["light"]) and min(inside_x, inside_y) >= LIGHT_D + 2.0
    hole = circle(W / 2, Dp / 2, LIGHT_D / 2, 96) if z.light else CS()
    stones = []
    y_hi, y_lo = -1.6, -z.mF + 3.4 + t + 1.4
    n_st = max(1, int((y_hi - y_lo) // (3.0 * k)))
    for i, y in enumerate(np.linspace(y_lo + 1.2 * k, y_hi - 1.2 * k, n_st) if n_st > 1 else [(y_lo + y_hi) / 2]):
        stones.append(CS.circle(1.0, 32).scale((2.0 * k, 1.2 * k)).translate((W / 2 + (0.8 if i % 2 else -0.8) * k, y)))
    parts["Base"] = Part("Base", base_cs, base_cs, mat((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -z.tb)), z.tb,
                         holes=hole, detail=U(ring, *stones))

    # slots where tabs go in, and keep raised details off where parts stand
    for p in parts.values():
        for tab, dst_name in p.tabs:
            dst = parts[dst_name]
            local = makers.extrude(tab, p.t).transform(p.M).transform(inverse(dst.M))
            slot = slices_in(local, (0.01, dst.t / 2, dst.t - 0.01))
            if not slot.is_empty():
                dst.slots = U(dst.slots, slot.offset(c, MITER))
    for p in parts.values():
        placed = makers.extrude(p.flat(), p.t).transform(p.M)
        for q in parts.values():
            if q is p:
                continue
            local = placed.transform(inverse(q.M))
            bb = local.bounding_box()
            if bb[2] > q.t + 0.25 or bb[5] < q.t + 0.15:
                continue
            foot = local.slice(q.t + 0.2)
            if not foot.is_empty():
                q.keep = U(q.keep, foot.offset(0.6, MITER))
    return z, parts


# ----------------------------------------------------------------------------
# The card
# ----------------------------------------------------------------------------
def gates_for(outline, keep, x0, x1, bar_lo, bar_hi):
    """Two gates from the part to the bars below (bar_lo = the top of the bar under it) or above (bar_hi = the bottom of
    the bar over it). Gates keep off the tabs, so a nub left after snapping never spoils a fit."""
    cands = []
    for x in np.arange(x0 + 1.2, x1 - 1.2, 0.6):
        strip = rect(x - 0.5, -1e4, x + 0.5, 1e4)
        if not (strip ^ keep).is_empty():
            continue
        seg = outline ^ strip
        if seg.is_empty():
            continue
        b = seg.bounds()
        cands.append((b[1] - bar_lo, x, "down", b[1]))
        cands.append((bar_hi - b[3], x, "up", b[3]))
    if not cands:
        return []
    mid = (x0 + x1) / 2
    left = [cd for cd in cands if cd[1] <= mid - 0.1 * (x1 - x0)]
    right = [cd for cd in cands if cd[1] >= mid + 0.1 * (x1 - x0)]
    picks = []
    for side in (left, right):
        if side:
            down = min((cd for cd in side if cd[2] == "down"), default=None, key=lambda cd: cd[0])
            best = min(side, key=lambda cd: cd[0])
            picks.append(down if down is not None and down[0] <= best[0] + 4.0 else best)
    if not picks:
        picks = [min(cands, key=lambda cd: cd[0])]
    out = []
    for length, x, way, at in picks:
        if way == "down":
            g = poly([(x - GATE_W / 2, bar_lo - 0.3), (x + GATE_W / 2, bar_lo - 0.3), (x + GATE_NECK / 2, at + GATE_IN), (x - GATE_NECK / 2, at + GATE_IN)])
        else:
            g = poly([(x - GATE_NECK / 2, at - GATE_IN), (x + GATE_NECK / 2, at - GATE_IN), (x + GATE_W / 2, bar_hi + 0.3), (x - GATE_W / 2, bar_hi + 0.3)])
        out.append(g)
    return out


def card_layout(pieces, bed):
    """Rows of parts on as few cards as it takes. pieces: [{"name", "cs", "keep", "solids": (base, detail, accent)}]."""
    limit_w = bed[0] - 10 - 2 * (FRAME_W + GAP)
    limit_h = bed[1] - 10
    for pc in pieces:
        b = pc["cs"].bounds()
        pc["turn"] = (b[3] - b[1]) > 1.45 * (b[2] - b[0]) or (b[2] - b[0]) > limit_w
        if pc["turn"]:
            pc["cs"] = pc["cs"].rotate(90)
            pc["keep"] = pc["keep"].rotate(90)
            pc["solids"] = tuple(sol.rotate((0, 0, 90)) for sol in pc["solids"])
            b = pc["cs"].bounds()
        pc["w"], pc["h"], pc["lo"] = b[2] - b[0], b[3] - b[1], (b[0], b[1])
    rows = []
    for pc in sorted(pieces, key=lambda p: (-p["h"], -p["w"])):
        for row in rows:
            if row["w"] + GAP + pc["w"] <= limit_w + 1e-6:
                row["items"].append(pc)
                row["w"] += GAP + pc["w"]
                break
        else:
            rows.append({"items": [pc], "w": pc["w"], "h": pc["h"]})
    cards, cur = [], []
    for row in rows:
        trial = cur + [row]
        hgt = LABEL_H + FRAME_W + 2 * GAP + sum(r["h"] for r in trial) + (len(trial) - 1) * (2 * GAP + BAR_W)
        if cur and hgt > limit_h:
            cards.append(cur)
            cur = [row]
        else:
            cur = trial
    if cur:
        cards.append(cur)
    return cards


def make_card(rows, label, font, slots, k):
    width = max(r["w"] for r in rows) + 2 * (FRAME_W + GAP)
    width = max(width, 60.0)
    y = LABEL_H + GAP
    placed_rows = []
    for n, row in enumerate(rows):
        placed_rows.append((y, row))
        y += row["h"]
        if n < len(rows) - 1:
            y += GAP + BAR_W + GAP
    height = y + GAP + FRAME_W
    outer = soft(rect(0, 0, width, height), 3.0)
    inner = soft(rect(FRAME_W, LABEL_H, width - FRAME_W, height - FRAME_W), 1.5)
    frame = outer - inner
    bars = []
    gates = []
    base_solids, det_solids, acc_solids = [], [], []
    inner_w = width - 2 * (FRAME_W + GAP)
    for n, (y0, row) in enumerate(placed_rows):
        if n > 0:
            bars.append(rect(FRAME_W - 0.5, y0 - GAP - BAR_W, width - FRAME_W + 0.5, y0 - GAP))
        bar_lo = y0 - GAP
        bar_hi = y0 + row["h"] + GAP
        used = sum(pc["w"] for pc in row["items"])
        space = max(GAP, (inner_w - used) / (len(row["items"]) + 1))
        if len(row["items"]) == 1:
            space = (inner_w - used) / 2
        x = FRAME_W + GAP + space
        if space * (len(row["items"]) + 1) + used > inner_w + 1e-6:
            x = FRAME_W + GAP
            space = GAP
        for pc in row["items"]:
            dx, dy = x - pc["lo"][0], y0 - pc["lo"][1]
            cs = pc["cs"].translate((dx, dy))
            keep = pc["keep"].translate((dx, dy))
            gates += gates_for(cs, keep, x, x + pc["w"], bar_lo, bar_hi)
            base, det, acc = pc["solids"]
            base_solids.append(base.translate((dx, dy, 0)))
            det_solids.append(det.translate((dx, dy, 0)))
            acc_solids.append(acc.translate((dx, dy, 0)))
            pc["at"] = (dx, dy)
            x += pc["w"] + space
    frame_solid = makers.extrude(U(frame, *bars), FRAME_H)
    gate_solid = makers.extrude(U(*gates), GATE_T)
    card = M.batch_boolean([frame_solid, gate_solid] + base_solids, manifold3d.OpType.Add)
    words = text2d.text_shape(label, font, 4.2) if label else CS()
    if not words.is_empty():
        ww, wh = makers.size_of(words)
        sc = min(1.0, (width - 16) / ww, (LABEL_H - 3.0) / wh)
        words = makers.centred(words).scale((sc, sc)).translate((width / 2, LABEL_H / 2))
        det_solids.append(makers.extrude(words, UP, FRAME_H))
    det = makers.union_solids([d for d in det_solids if not d.is_empty()])
    acc = makers.union_solids([a for a in acc_solids if not a.is_empty()])
    return card, det, acc, (width, height)


# ----------------------------------------------------------------------------
# The template
# ----------------------------------------------------------------------------
def kit_card(s, output, folder=None, bed=None):
    made = Made()
    bed = bed or (256.0, 256.0, 256.0)
    look = style(s["style"])
    z, parts = build(s, look)
    base_slot, det_slot, acc_slot = int(s["base_slot"]), int(s["detail_slot"]), int(s["accent_slot"])

    # the house put together, for the 3D view
    shown = []
    for p in parts.values():
        base, det, acc = p.solids()
        shown.append((base_slot, base.transform(p.M), p.name))
        if not det.is_empty():
            shown.append((det_slot, det.transform(p.M), p.name + " (details)"))
        if not acc.is_empty():
            shown.append((acc_slot, acc.transform(p.M), p.name + " (accent)"))

    made.home_solids = list(shown)                     # the Home picture: just the house
    # the card(s)
    pieces = []
    for p in parts.values():
        keep = U(*[tb.offset(1.0, MITER) for tb, _ in p.tabs]) if p.tabs else CS()
        pieces.append({"name": p.name, "cs": p.flat(), "keep": keep, "solids": p.solids()})
    cards = card_layout(pieces, bed)
    label = (s.get("card_text") or "").strip() or look["name"]
    made.plates = []
    sizes = []
    house_box = makers.union_solids([sol for _, sol, _ in shown]).bounding_box()
    off_x = house_box[3] + 25.0
    for n, rows in enumerate(cards):
        card, det, acc, size = make_card(rows, label if len(cards) == 1 else f"{label} {n + 1}/{len(cards)}", s["font"], None, z.k)
        sizes.append(size)
        objs = [(base_slot, card, "Kit card")]
        if not det.is_empty():
            objs.append((det_slot, det, "Kit card (details)"))
        if not acc.is_empty():
            objs.append((acc_slot, acc, "Kit card (accent)"))
        made.plates.append({"id": f"card{n + 1}", "title": f"Card {n + 1}" if len(cards) > 1 else "Kit card",
                            "objects": [{"name": f"Kit card {n + 1}" if len(cards) > 1 else "Kit card", "parts": objs}]})
        for slot, sol, name in objs:                 # the card lies beside the house in the 3D view
            shown.append((slot, sol.translate((off_x, house_box[1] - 10 + n * 0, house_box[2])), name))
        off_x += size[0] + 15
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.preview = shown
    made.view = 0.7
    made.palette = palette(s, look)

    # what to say
    n_parts = len(parts)
    across = z.W + z.mL + z.mR
    made.notes.append(f"A {look['name']} kit card ({look.get('theme', '')}): {n_parts} parts on "
                      f"{'one card' if len(cards) == 1 else f'{len(cards)} cards'} "
                      f"({', '.join(f'{w:.0f} x {h:.0f} mm' for w, h in sizes)}). Put together, the house is about "
                      f"{across:.0f} mm across the base and {z.H + z.W / 2 + z.tb:.0f} mm tall.")
    made.notes.append(f"Parts are {z.t:.1f} mm thick; every slot is {z.t + 2 * z.c:.2f} mm wide ({z.c:g} mm of air each side), "
                      "whatever size you pick. Too tight or too loose? Change \"How the slots fit\".")
    if z.light:
        made.notes.append(f"The base has a {LIGHT_D:g} mm hole in the middle: stand the house over a battery tea light and it shines "
                          "out through the windows and the cut-out motif. Battery lights only, never a real candle.")
    elif s["light"]:
        made.notes.append("The house is too small inside for a tea light, so the base has no hole. Pick a bigger size for one.")
    made.notes.append("Print it in the base colour with a colour change (or a second filament) at the raised details "
                      f"({z.t:.1f} mm up) and the accent on the door and tag. The frame stands taller than the parts, so it "
                      "reads as a frame. Snap the parts off with a little twist and trim the nubs with a craft knife.")
    if z.words and z.letter and z.letter < 3.2:
        made.warnings.append(f"The words on the tag come out only {z.letter:.1f} mm tall, which may not print clearly. "
                             "Use fewer words, or a bigger size.")
    made.notes.append("Once snapped out, some pieces (the chimney, the tag, the little extras) are small enough to be a choking "
                         "hazard: not for children under 3. This is a size note only, not a safety test or a certification.")
    for w, h in sizes:
        if w > bed[0] or h > bed[1]:
            made.warnings.append(f"A card is {w:.0f} x {h:.0f} mm, bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. "
                                 "Pick a smaller size.")
            break
    made.extra_files.append(("steps.txt", steps_text(z, s, look, parts).encode("utf-8"), "how to put the kit together"))
    return made


def palette(s, look):
    out = [None] * 8
    for key, part in (("base_slot", "base"), ("detail_slot", "detail"), ("accent_slot", "accent")):
        n = int(s[key]) - 1
        if out[n] is None:
            out[n] = look[part]["hex"].lower()
    from . import colors
    return [c or colors.SLOT_COLORS[i] for i, c in enumerate(out)]


def steps_text(z, s, look, parts) -> str:
    out = [f"KIT CARD - {look['name']}", "", "WHAT'S ON THE CARD"]
    out += [f"  {name}" for name in parts]
    out += ["", "PUTTING IT TOGETHER (no glue needed)", ""]
    steps = ["Snap every part off the card with a little twist (don't pull straight). Trim any nub with a craft knife or a nail file.",
             "Hold the front gable (the one with the door) with its raised details facing away from you. Push the end tabs of both "
             "side walls into its two pairs of slots, raised details facing out.",
             "Push the back gable onto the other ends of the side walls, so their tabs come through its slots. You now have a box.",
             "Press the box down into the base, so all the little tabs underneath go into the slots. The door faces the front, "
             "where the tag goes.",
             "Lay the left roof panel on the left slopes, so the tabs on the gables come up through its slots. Then the right one: "
             "its top edge tucks just under the left panel's edge at the ridge."]
    if "Chimney" in parts:
        steps.append("Push the chimney's tab down into the slot in the right roof panel.")
    steps.append("Stand the two extras and the tag in their slots in the base.")
    if z.light:
        steps.append("For a glow, stand the finished house over a battery tea light: it fits up through the round hole in the base. "
                     "Battery lights only, never a real candle.")
    for n, st in enumerate(steps, 1):
        out.append(f"{n}. {st}")
    out += ["", "Everything lifts apart again to pack flat. Slots too tight or loose? Change \"How the slots fit\" and make it again.", ""]
    return "\n".join(out)


def _style_options():
    return {st["id"]: st["name"] for st in styles()}


TEMPLATES = {
    "kit_card": {
        "title": "Kit card", "group": GROUP, "outputs": ["3d"], "build": kit_card, "needs_folder": True,
        "about": "A little themed house that prints as one flat card of parts in a frame. Snap them out and slot them together "
                 "(no glue): walls, roof, chimney, two little trees or mushrooms, and a tag with your words. Windows are cut through "
                 "so a battery tea light shines out.",
        "fields": [
            CHOICE("style", "Look", styles()[0]["id"], _style_options()),
            CHOICE("size", "Size", "small", {key: v[1] for key, v in SIZES.items()}),
            F("tag_text", "Words on the tag (empty: the look's own words)", "text", ""),
            FONT("Fredoka Bold"),
            CHOICE("roof", "Roof", "style", {"style": "As the look has it", "tiles": "Tiles", "thatch": "Thatch", "planks": "Planks",
                                             "scallops": "Scalloped shingles", "snow": "Snow on top"}),
            CHOICE("edge_trim", "Edge trim", "style", {"style": "As the look has it", "drips": "Icicle drips", "scallops": "Scallops",
                                                       "zigzag": "Zigzag", "none": "Plain"}),
            CHOICE("windows", "Windows", "style", {"style": "As the look has it", "square_cross": "Square, four panes",
                                                   "arched": "Arched", "round": "Round", "star": "Star"}),
            CHOICE("motif", "Cut-out motif", "style", {"style": "As the look has it", "snowflake": "Snowflake", "star": "Star",
                                                       "heart": "Heart", "sun": "Sun", "leaf": "Leaf", "shell": "Shell", "paw": "Paw"}),
            CHOICE("door", "Door", "style", {"style": "As the look has it", "arched": "Arched", "square": "Square", "round": "Round"}),
            CHOICE("extras", "Little extras", "style", {"style": "As the look has it", "pine_trees": "Pine trees", "acacia_trees": "Acacia trees",
                                                        "palm_trees": "Palm trees", "mushrooms": "Mushrooms", "cacti": "Cacti"}),
            CHECK("chimney", "Chimney", True),
            CHECK("light", "Hole for a battery tea light", True),
            F("card_text", "Words on the card's frame (empty: the look's name)", "text", ""),
            CHOICE("fit", "How the slots fit", "standard", {key: v[1] for key, v in FITS.items()}),
            MM("part_t", "Part thickness", 1.8, 1.4, 3.0, step=0.2),
            SLOT("base_slot", "Base colour", 1), SLOT("detail_slot", "Detail colour (raised lines)", 2),
            SLOT("accent_slot", "Accent colour (door, tag words)", 3),
        ]},
}


def _join_library():
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser helpers") if "Laser helpers" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
