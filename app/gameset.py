"""Games in a gift box: a classic game wearing a themed costume, packed in a box that fits the set exactly
(research/ideas-from-reels.md, Reel 4 and Build list 5; build plan item 2, 22 November 2026).

- Dominoes: a double-six set (28 tiles) or a little double-three set (10), with the pips standing up in a second colour
  (chocolate chips, seeds, spots, paw prints...), a textured top (crumbs, sand ripples, wood grain...) and a line across
  the middle. They stand on their long edges in two rows in the box, with finger notches to get them out.
- Noughts and crosses: the box's lid is the board; five pieces each (two themed shapes, two colours) store in shaped
  pockets in the box.
- Memory pairs: square tiles with a raised picture on one side, plain on the back, stored in stacks in the box.

Every box is shaped by its look (a biscuit tin, a crate, a stone basin...) and stands on a plinth in the accent colour. Its
lid prints the right way up in layers: a raised rim, a shadow gap, a raised panel, and the label as a themed badge in its own
pocket; a thin collar on the box's rim fits a groove under the lid. Gaps are your printer's push-fit gap plus a little, and
never grow with the size. The look of the second version came from ChatGPT's critique: research/games-art-direction.md.
The looks (themes, colours, shapes) were written by ChatGPT as art director: gameset_styles.json.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import manifold3d
import numpy as np

from . import chatgpt, makers, repair, text2d
from .makers import CHECK, CHOICE, FONT, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
MITER = manifold3d.JoinType.Miter
GROUP = "Games and puzzles"
U = makers.union
poly = makers.poly

STYLES_FILE = Path(__file__).with_name("gameset_styles.json")
SIZES = {"small": (0.82, "Small"), "standard": (1.0, "Standard"), "chunky": (1.2, "Chunky, for little hands")}
TEX = 0.45             # textures are cut this deep into a tile's face
RAIL, FACE_D = 1.8, 0.7            # a tile's rolled rail round the edge, and how far its face is sunk inside it
PIP_H = 1.5            # pips and memory pictures stand this tall from the face (so 0.8 mm above the rail)
PIP_ABOVE = PIP_H - FACE_D         # how far a domino's pips stand above the tile
MEM_ABOVE = PIP_H - FACE_D + 0.5   # and a memory tile's picture (with its higher middle)
BADGE = 0.8            # a piece's raised badge
WALL, FLOOR = 2.4, 1.6
PLINTH_H, PLINTH_OUT = 2.6, 1.4    # the box stands on a plinth in the accent colour, this tall and this far out
BAND_H, BAND_OUT = 2.0, 1.2        # a band round the box's top, standing out on a 45-degree shoulder
COLLAR_H, COLLAR_T = 1.8, 1.2      # the thin collar on the box's rim that the lid's groove fits over
CLEAR = 0.6            # room between what's in the box and the lid
LID_T = 3.2            # the lid's plate
RIM_W, RIM_H = 3.0, 1.0            # the lid's raised outer rim
REVEAL_W, REVEAL_D = 1.2, 0.6      # the shadow gap inside the rim
PANEL_H = 1.4          # the lid's raised panel
POCKET_GAP, POCKET_D = 1.0, 0.7    # the badge sits in a pocket in the panel, with this much shadow gap round it
BADGE_T, WORDS = 1.5, 0.7          # the badge's thickness, and its words, frame and rivets on top
WELL = 1.4             # the noughts and crosses squares are sunk this deep into the panel
POOL = ["heart", "star", "paw", "bone", "snowflake", "tree", "sun", "moon", "leaf", "shell", "starfish", "flower", "ladybird",
        "strawberry", "lemon", "cookie", "fish", "mushroom", "elephant", "turtle", "bee", "acacia"]


def styles() -> list:
    try:
        return json.loads(STYLES_FILE.read_text(encoding="utf-8"))["looks"]
    except (OSError, ValueError, KeyError):
        c = lambda n, h: {"name": n, "hex": h}      # noqa: E731
        return [{"id": "plain", "name": "Plain", "set_name": "Classic", "theme": "", "for": "", "why": "",
                 "tile": c("White", "#F2F2EE"), "pip": c("Black", "#222222"), "accent": c("Red", "#C8102E"),
                 "box": c("Blue", "#2A5BD7"), "words": c("White", "#FFFFFF"), "tile_shape": "rounded", "texture": "smooth",
                 "pip_shape": "spot", "divider": "groove", "piece_a": "heart", "piece_b": "star",
                 "memory": ["heart", "star", "paw", "sun", "moon", "leaf", "flower", "fish"], "box_style": "plain", "lid_motif": "star"}]


def style(key):
    return next((st for st in styles() if st["id"] == key), styles()[0])


def choose(s, key, look):
    return look[key] if s.get(key, "style") == "style" else s[key]


def fit_gap(extra=0.1):
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


# ----------------------------------------------------------------------------
# Flat shapes
# ----------------------------------------------------------------------------
def rect(x0, y0, x1, y1):
    return CS.square((x1 - x0, y1 - y0)).translate((x0, y0))


def circle(cx, cy, r, n=40):
    return CS.circle(r, n).translate((cx, cy))


def ellipse(cx, cy, rx, ry, n=48):
    return CS.circle(1.0, n).scale((rx, ry)).translate((cx, cy))


def stroke(pts, w):
    dots = [CS.circle(w / 2, 16).translate((float(x), float(y))) for x, y in pts]
    if len(dots) == 1:
        return dots[0]
    return U(*[CS.batch_hull([a, b]) for a, b in zip(dots, dots[1:])])


def soft(cs, r):
    return cs.offset(-r, ROUND).offset(r, ROUND, circular_segments=32) if not cs.is_empty() else cs


def fit_to(cs, size):
    """Centre a shape and make it `size` mm across its longer side."""
    cs = makers.centred(cs)
    w, h = makers.size_of(cs)
    k = size / max(w, h, 1e-9)
    return cs.scale((k, k))


def icon(kind, size):
    """A chunky picture `size` mm across (its longer side), centred: game pieces, memory pictures, the lid's motif."""
    return fit_to(_icon_unit(kind), size)


def icon_detail(kind, size):
    """The lines carved into a picture (an elephant's ear, eye and toes; a turtle's shell plates; a shell's ribs; a
    starfish's dots), placed to match icon(kind, size)."""
    det = _detail_unit(kind)
    if det.is_empty():
        return CS()
    b = _icon_unit(kind).bounds()
    k = size / max(b[2] - b[0], b[3] - b[1])
    return det.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)).scale((k, k))


def _detail_unit(kind):
    c = circle
    if kind == "elephant":
        ear = (c(0.0, 0.1, 0.22) - c(0.0, 0.1, 0.185)) ^ rect(-0.3, -0.2, 0.16, 0.4)
        eye = stroke([(0.29 + 0.055 * math.cos(t), 0.2 + 0.045 * math.sin(t)) for t in np.linspace(math.pi * 1.1, math.pi * 1.9, 7)], 0.032)
        toes = U(*[stroke([(x + dx, -0.38), (x + dx, -0.34)], 0.022) for x in (-0.34, -0.06, 0.2) for dx in (-0.035, 0.035)])
        return U(ear, eye, toes)
    if kind == "turtle":
        hexa = CS.circle(0.11, 6).translate((0, 0.02))
        lines = [stroke([(0.11 * math.cos(math.radians(60 * i)), 0.02 + 0.11 * math.sin(math.radians(60 * i))),
                         (0.3 * math.cos(math.radians(60 * i)), 0.02 + 0.22 * math.sin(math.radians(60 * i)))], 0.025) for i in range(6)]
        rim = ellipse(0, 0.02, 0.36, 0.27).offset(-0.045, ROUND) - ellipse(0, 0.02, 0.36, 0.27).offset(-0.07, ROUND)
        return U(hexa.offset(0.0125) - hexa.offset(-0.0125), *lines, rim)
    if kind == "shell":
        return U(*[stroke([(0.08 * math.cos(math.radians(b)), 0.08 * math.sin(math.radians(b)) - 0.3),
                           (0.45 * math.cos(math.radians(b)), 0.45 * math.sin(math.radians(b)) - 0.3)], 0.025) for b in np.linspace(38, 142, 6)])
    if kind == "starfish":
        return U(*[c(r * math.cos(math.radians(90 + 72 * i)), r * math.sin(math.radians(90 + 72 * i)), 0.028, 12)
                   for i in range(5) for r in (0.14, 0.24, 0.33)])
    if kind == "fish":
        gill = stroke([(-0.13 + 0.08 * math.cos(t), 0.08 * math.sin(t)) for t in np.linspace(-1.0, 1.0, 7)], 0.03)
        tail = U(stroke([(0.3, 0.0), (0.45, 0.12)], 0.025), stroke([(0.3, 0.0), (0.45, -0.12)], 0.025))
        return U(gill, tail)
    if kind == "acacia":
        return U(*[stroke([(x - 0.06, y), (x + 0.06, y + 0.02)], 0.025) for x, y in ((-0.2, 0.27), (0.04, 0.3), (0.25, 0.25))])
    return CS()


def _icon_unit(kind):
    """A picture in its own units (about 1 across), before it is sized."""
    c, e = circle, ellipse
    if kind == "heart":
        cs = makers.heart(1.0, 0.9)
    elif kind == "star":
        cs = soft(makers.star(1.0, 1.0, 5, 0.5), 0.03)
    elif kind == "paw":
        cs = makers._paw()
    elif kind == "bone":
        cs = U(rect(-0.36, -0.1, 0.36, 0.1), *[c(x, y, 0.15) for x in (-0.38, 0.38) for y in (-0.11, 0.11)])
    elif kind == "snowflake":
        cs = makers._snowflake().offset(0.05, ROUND)
    elif kind == "tree":
        tiers = [soft(poly([(-w / 2, y), (w / 2, y), (0, y + 0.42)]), 0.03) for w, y in ((1.0, 0.0), (0.8, 0.22), (0.6, 0.44))]
        cs = U(*tiers, rect(-0.09, -0.16, 0.09, 0.02))
    elif kind == "sun":
        rays = [poly([(0.27 * math.cos(a - 0.26), 0.27 * math.sin(a - 0.26)), (0.52 * math.cos(a), 0.52 * math.sin(a)),
                      (0.27 * math.cos(a + 0.26), 0.27 * math.sin(a + 0.26))]) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        cs = soft(U(c(0, 0, 0.3), *rays), 0.02)
    elif kind == "moon":
        cs = soft(c(0, 0, 0.5) - c(0.24, 0.12, 0.42), 0.02)
    elif kind == "leaf":
        blade = c(0.33, 0, 0.6, 64) ^ c(-0.33, 0, 0.6, 64)
        cs = U(blade, rect(-0.03, -0.62, 0.03, -0.35)).rotate(-35)
    elif kind == "shell":                                     # a scallop shell: a fan with a scalloped rim and two little ears
        fan = poly([(0, -0.3)] + [(0.55 * math.cos(math.radians(b)), 0.55 * math.sin(math.radians(b)) - 0.3) for b in np.linspace(20, 160, 40)])
        rim = U(*[c(0.52 * math.cos(math.radians(b)), 0.52 * math.sin(math.radians(b)) - 0.3, 0.06) for b in np.linspace(24, 156, 9)])
        ears = soft(rect(-0.2, -0.38, 0.2, -0.26), 0.03)
        cs = U(soft(fan, 0.03), rim, ears)
    elif kind == "starfish":
        cs = soft(makers.star(1.0, 1.0, 5, 0.42), 0.07)
    elif kind == "flower":
        cs = makers._flower() - c(0, 0, 0.08)
    elif kind == "ladybird":
        body = c(0, -0.05, 0.42)
        head = c(0, 0.36, 0.17)
        spots = U(*[c(x, y, 0.07) for x, y in ((-0.2, 0.05), (0.2, 0.05), (-0.17, -0.22), (0.17, -0.22))])
        cs = U(body - spots - rect(-0.015, -0.47, 0.015, 0.3), head)
    elif kind == "strawberry":
        berry = soft(U(poly([(-0.36, 0.2), (0.36, 0.2), (0, -0.5)]), c(-0.18, 0.18, 0.2), c(0.18, 0.18, 0.2)), 0.08)
        crown = U(*[poly([(0, 0.32), (0.3 * math.cos(a), 0.32 + 0.16 * math.sin(a) + 0.05), (0.06 * math.cos(a + 0.5), 0.32)])
                    for a in np.linspace(math.radians(10), math.radians(170), 5)], rect(-0.025, 0.3, 0.025, 0.52))
        seeds = U(*[e(x, y, 0.025, 0.04) for x, y in ((-0.15, 0.1), (0.15, 0.1), (0, 0.02), (-0.1, -0.12), (0.1, -0.12), (0, -0.28))])
        cs = U(berry - seeds, crown)
    elif kind == "lemon":
        ring = c(0, 0, 0.5)
        segs = U(*[poly([(0.06 * math.cos(a), 0.06 * math.sin(a))] + [(0.4 * math.cos(b), 0.4 * math.sin(b)) for b in
                                                                       np.linspace(a - 0.3, a + 0.3, 5)]) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
        cs = ring - soft(segs, 0.02)
    elif kind == "cookie":
        pts = [((0.5 + 0.025 * math.sin(7 * a) + 0.015 * math.sin(13 * a)) * math.cos(a), (0.5 + 0.025 * math.sin(7 * a)) * math.sin(a))
               for a in np.linspace(0, 2 * math.pi, 90, endpoint=False)]
        chips = U(*[soft(poly([(x - 0.07, y - 0.05), (x + 0.07, y - 0.05), (x, y + 0.08)]), 0.015) for x, y in
                    ((-0.2, 0.18), (0.16, 0.22), (0.0, -0.02), (-0.22, -0.2), (0.22, -0.16))])
        cs = poly(pts) - chips
    elif kind == "fish":
        body = e(-0.08, 0, 0.38, 0.25)
        tail = soft(poly([(0.22, 0), (0.5, 0.22), (0.5, -0.22)]), 0.03)
        fin = soft(poly([(-0.18, 0.2), (0.05, 0.3), (0.1, 0.18)]), 0.03)
        cs = U(body, tail, fin) - c(-0.28, 0.06, 0.045)
    elif kind == "mushroom":
        cap = e(0, 0.05, 0.5, 0.42) ^ rect(-1, 0.05, 1, 1)
        cap = soft(U(cap, e(0, 0.05, 0.5, 0.06)), 0.04)
        cs = U(cap, soft(rect(-0.16, -0.45, 0.16, 0.08), 0.06)) - U(c(-0.2, 0.22, 0.06), c(0.12, 0.3, 0.07), c(0.28, 0.12, 0.045))
    elif kind == "elephant":                                  # a cute elephant: a big round head and ear, a short body, stubby legs
        head = c(0.16, 0.12, 0.3)
        ear = c(0.0, 0.1, 0.22)
        body = soft(rect(-0.44, -0.24, 0.06, 0.12), 0.14)
        trunk = stroke([(0.42, 0.02), (0.5, -0.1), (0.58, -0.08), (0.61, 0.02)], 0.13)
        legs = U(*[soft(rect(x - 0.085, -0.4, x + 0.085, -0.14), 0.05) for x in (-0.34, -0.06, 0.2)])
        tail = stroke([(-0.44, 0.04), (-0.51, -0.06)], 0.045)
        cs = U(head, ear, body, trunk, legs, tail)
    elif kind == "turtle":
        shell_ = e(0, 0.02, 0.36, 0.27)
        head = c(-0.43, 0.04, 0.12)
        legs = U(*[e(x, y, 0.09, 0.065) for x in (-0.22, 0.22) for y in (-0.24, 0.26)])
        tail = poly([(0.34, 0.05), (0.48, 0.0), (0.34, -0.03)])
        cs = U(shell_, head, legs, tail)
    elif kind == "bee":
        body = e(0, -0.05, 0.34, 0.25)
        stripes = U(rect(-0.1, -0.22, -0.02, 0.12), rect(0.08, -0.22, 0.16, 0.12))
        wings = U(e(-0.1, 0.27, 0.13, 0.18), e(0.12, 0.27, 0.13, 0.18))
        sting = poly([(0.32, -0.02), (0.46, -0.06), (0.32, -0.12)])
        cs = U(body - stripes, wings, sting, c(-0.3, -0.05, 0.13)) - c(-0.36, 0.0, 0.03)
    elif kind == "acacia":                                    # a flat-topped tree with a cloudy canopy and grass at its foot
        canopy = U(*[c(x, y, r) for x, y, r in ((-0.33, 0.24, 0.14), (-0.16, 0.31, 0.17), (0.05, 0.33, 0.18), (0.24, 0.29, 0.16),
                                                 (0.37, 0.21, 0.12))], e(0.0, 0.18, 0.44, 0.1))
        trunk = U(poly([(-0.1, -0.42), (0.1, -0.42), (0.06, -0.05), (-0.06, -0.05)]), stroke([(0, -0.08), (-0.2, 0.16)], 0.12),
                  stroke([(0, -0.06), (0.19, 0.16)], 0.12), stroke([(0, -0.04), (0.02, 0.18)], 0.1))
        grass = U(*[poly([(x - 0.06, -0.42), (x + 0.06, -0.42), (x + dx, -0.3)]) for x, dx in ((-0.2, -0.05), (-0.13, 0.0), (0.13, 0.0), (0.2, 0.05))])
        cs = U(soft(canopy, 0.02), trunk, grass, soft(rect(-0.26, -0.5, 0.26, -0.41), 0.03))
    else:
        cs = CS.circle(0.5, 48)
    return cs


def pip(kind, size, rng):
    """One domino pip, `size` mm across."""
    if kind == "chip":
        cs = soft(poly([(-0.5, -0.38), (0.5, -0.38), (0.0, 0.5)]), 0.24)
    elif kind == "seed":
        cs = CS.batch_hull([CS.circle(0.32, 32).translate((0, -0.12)), CS.circle(0.1, 20).translate((0, 0.38))])
    elif kind == "paw":
        cs = makers._paw()
    elif kind == "star":
        cs = soft(makers.star(1.0, 1.0, 5, 0.5), 0.04)
    elif kind == "shell":
        return icon("shell", size).rotate(rng.uniform(-20, 20))
    elif kind == "sprinkle":
        cs = stroke([(-0.5, 0), (0.5, 0)], 0.36).rotate(rng.uniform(0, 180))
    elif kind == "flower":
        cs = makers._flower()
    elif kind == "heart":
        cs = makers.heart(1.0, 0.9)
    else:
        cs = CS.circle(0.5, 40)
    cs = fit_to(cs, size)
    return cs.rotate(rng.uniform(-35, 35)) if kind in ("chip", "seed") else cs


def outline(shape, L, W, rng):
    """A tile's outline, L x W, centred."""
    if shape == "biscuit":
        base = makers.rounded_rect(L, W, W * 0.2)
        pts = []
        for x, y in base.to_polygons()[0]:
            pts.append((x, y))
        P = np.array(pts)
        cx = P - P.mean(axis=0)
        n = cx / np.maximum(np.linalg.norm(cx, axis=1, keepdims=True), 1e-9)
        t = np.linspace(0, 2 * math.pi, len(P), endpoint=False)
        ph1, ph2 = rng.uniform(0, 6.3), rng.uniform(0, 6.3)
        wob = 0.35 * np.sin(9 * t + ph1) + 0.2 * np.sin(17 * t + ph2)
        return soft(poly(P + n * wob[:, None]), 0.4)
    if shape == "scalloped":
        r = W * 0.075
        inner = makers.rounded_rect(L - 2 * r, W - 2 * r, W * 0.12)
        bumps = []
        for x, y, *_ in _along_closed(inner, 2 * r * 0.95):
            bumps.append(CS.circle(r, 24).translate((x, y)))
        return soft(U(inner, *bumps), 0.25)
    if shape == "pebble":
        return soft(CS.circle(1.0, 96).scale((L / 2, W / 2)) + makers.rounded_rect(L * 0.94, W * 0.97, W * 0.3), 1.0)
    if shape == "plank":
        return poly([(-L / 2 + 1.2, -W / 2), (L / 2 - 1.2, -W / 2), (L / 2, -W / 2 + 1.2), (L / 2, W / 2 - 1.2),
                     (L / 2 - 1.2, W / 2), (-L / 2 + 1.2, W / 2), (-L / 2, W / 2 - 1.2), (-L / 2, -W / 2 + 1.2)])
    return makers.rounded_rect(L, W, W * 0.16)


def _along_closed(cs, step):
    pts = np.array(cs.to_polygons()[0])
    pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = seg.sum()
    n = max(4, int(total // step))
    out = []
    for d in np.linspace(0, total, n, endpoint=False):
        i = int(np.searchsorted(np.cumsum(seg), d, side="right"))
        i = min(i, len(seg) - 1)
        before = np.cumsum(seg)[i] - seg[i]
        f = (d - before) / max(seg[i], 1e-9)
        p = pts[i] + (pts[i + 1] - pts[i]) * f
        out.append((p[0], p[1]))
    return out


def texture(kind, L, W, rng):
    """The pattern cut into a tile's top (in the tile's own coordinates, centred)."""
    out = []
    if kind == "crumbs":
        for _ in range(int(L * W / 9)):
            x, y = rng.uniform(-L / 2, L / 2), rng.uniform(-W / 2, W / 2)
            r = rng.uniform(0.25, 0.55)
            out.append(CS.circle(r, 7).rotate(rng.uniform(0, 60)).translate((x, y)))
    elif kind == "wood_grain":
        for y in np.arange(-W / 2 + 1.6, W / 2, 2.2):
            ph = rng.uniform(0, 6.3)
            out.append(stroke([(x, y + 0.45 * math.sin(x / 4.0 + ph)) for x in np.linspace(-L / 2, L / 2, 30)], 0.5))
    elif kind == "sand_ripples":
        for x in np.arange(-L / 2 + 1.2, L / 2, 2.6):
            out.append(stroke([(x + 0.6 * math.sin(y / 2.4), y) for y in np.linspace(-W / 2, W / 2, 16)], 0.55))
    elif kind == "dots":
        for i, y in enumerate(np.arange(-W / 2, W / 2 + 0.1, 2.6)):
            for x in np.arange(-L / 2 + (i % 2) * 1.3, L / 2, 2.6):
                out.append(CS.circle(0.4, 12).translate((x, y)))
    elif kind == "quilted":
        for d in np.arange(-L, L, 4.2):
            out.append(stroke([(d - W, -W), (d + W, W)], 0.5))
            out.append(stroke([(d - W, W), (d + W, -W)], 0.5))
    elif kind == "scales":
        r = 1.9
        for j, y in enumerate(np.arange(-W / 2, W / 2 + r, r * 1.1)):
            for x in np.arange(-L / 2 - r + (j % 2) * r, L / 2 + r, 2 * r):
                ring = CS.circle(r + 0.25, 28).translate((x, y)) - CS.circle(r - 0.25, 28).translate((x, y))
                out.append(ring ^ rect(x - r - 1, y - r - 1, x + r + 1, y))
    return U(*out)


# ----------------------------------------------------------------------------
# The pieces
# ----------------------------------------------------------------------------
SPOTS = {0: [], 1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
         5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)], 6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)]}


class Kit:
    def __init__(self, s, look):
        self.s, self.look = s, look
        self.k = SIZES[s["size"]][0]
        self.font = s["font"]
        self.tile_shape = choose(s, "tile_shape", look)
        self.texture = choose(s, "texture", look)
        self.pip_shape = choose(s, "pip_shape", look)
        self.divider = choose(s, "divider", look)
        self.piece_a = choose(s, "piece_a", look)
        self.piece_b = choose(s, "piece_b", look)
        if self.piece_b == self.piece_a:
            self.piece_b = "star" if self.piece_a != "star" else "heart"
        self.slots = {key: int(s[key + "_slot"]) for key in ("tile", "pip", "accent", "box", "words")}


def domino(kit, a, b, rng):
    """One domino, lying face up: (tile, pips, divider) solids, and its size. Three levels, the way a moulded toy has them:
    a rolled rail round the edge, the face sunk inside it (with its texture), and the pips standing up as domes, each in a
    little moat; the line across the middle is a real valley or a raised divider."""
    if kit.tile_shape == "biscuit":
        return cookie_domino(kit, a, b, rng)
    k = kit.k
    W, L, T = 22.0 * k, 44.0 * k, 7.0 * k
    out = outline(kit.tile_shape, L, W, rng)
    body = makers.soft_extrude(out, T, 0.0, 1.2)
    face = soft(out.offset(-RAIL, ROUND), 0.8)
    z0 = T - FACE_D                                             # the face's floor
    pips = []
    pitch, size = W * 0.27, W * 0.17
    for half, n in ((-1, a), (1, b)):
        cx = half * L / 4
        for gx, gy in SPOTS[n]:
            pips.append(pip(kit.pip_shape, size, rng).translate((cx + gx * pitch, gy * pitch)))
    pips = U(*pips)
    face = U(face, pips.offset(1.1, ROUND)) ^ out.offset(-0.9, ROUND)        # (a narrow-ended pebble: the face reaches every pip)
    body = body - makers.extrude(face, FACE_D + 1.0, z0)
    line, valley = CS(), CS()
    span = W / 2 - RAIL - 1.6
    if kit.divider == "groove":
        valley = soft(rect(-1.1, -span, 1.1, span), 0.9)
    elif kit.divider == "dotted":
        line = U(*[CS.circle(0.95, 20).translate((0, y)) for y in np.linspace(-span + 0.9, span - 0.9, 4)])
    elif kit.divider == "wavy":
        line = stroke([(0.7 * math.sin(y / 1.6), y) for y in np.linspace(-span + 0.6, span - 0.6, 20)], 1.2)
    else:                                                       # vine: a wavy stem with leaves
        stem = [(0.5 * math.sin(y / 1.8), y) for y in np.linspace(-span + 0.6, span - 0.6, 20)]
        leaves = [CS.circle(1.0, 24).scale((1.7, 0.95)).rotate(35 if i % 2 else -35).translate((x + (1.5 if i % 2 else -1.5), y))
                  for i, (x, y) in enumerate(stem[3:-2:5])]
        line = U(stroke(stem, 1.0), *leaves)
    moat = pips.offset(0.85, ROUND) - pips.offset(0.15, ROUND)
    clear = U(moat, pips.offset(0.2, ROUND), line.offset(0.7, ROUND), valley.offset(0.6, ROUND))
    tex = (texture(kit.texture, L, W, rng) ^ face.offset(-0.7, ROUND)) - clear
    cuts = U(tex, moat)
    if not cuts.is_empty():
        body = body - makers.extrude(cuts, TEX + 1.0, z0 - TEX)
    if not valley.is_empty():
        body = body - makers.extrude(valley, 2.0, z0 - 0.8)
    if kit.texture == "crumbs":                                 # crumbs standing up too, so the face looks baked
        bumps = U(*[CS.circle(rng.uniform(0.4, 0.65), 9).translate((rng.uniform(-L / 2, L / 2), rng.uniform(-W / 2, W / 2)))
                    for _ in range(int(L * W / 45))]) ^ face.offset(-1.0, ROUND)
        bumps = bumps - clear - tex.offset(0.3, ROUND)
        if not bumps.is_empty():
            body = body + makers.soft_extrude(bumps, 0.4, z0, 0.2)
    pip_solid = makers.soft_extrude(pips, PIP_H, z0, 1.0) if not pips.is_empty() else M()
    line_solid = makers.soft_extrude(line, 1.0, z0, 0.4) if not line.is_empty() else M()
    return body, pip_solid, line_solid, (L, W, T)


def outer_only(cs):
    """A shape with its holes filled in (a pocket for a piece with holes in it needs no pillars standing in them)."""
    polys = [np.asarray(q) for q in cs.to_polygons()]
    keep = [q for q in polys if 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) > 0]
    return CS([q.tolist() for q in keep], manifold3d.FillRule.NonZero) if keep else cs


def biggest(cs):
    parts = cs.decompose()
    return max(parts, key=lambda q: q.area()) if len(parts) > 1 else cs


def memory_tile(kit, kind, rng):
    """A memory tile in three levels: a rolled rail, the face sunk inside it, and the picture standing up in a moat, with a
    second, higher level in its middle. The back is plain."""
    if kit.tile_shape == "pebble":
        return pebble_tile(kit, kind, rng)
    k = kit.k
    Q, T = 30.0 * k, 4.4 * k
    out = outline("rounded" if kit.tile_shape in ("biscuit", "plank") else kit.tile_shape, Q, Q, rng)
    out = makers.rounded_rect(Q, Q, Q * 0.16) if kit.tile_shape == "scalloped" else out
    body = makers.soft_extrude(out, T, 0.0, 1.2)
    face = soft(out.offset(-RAIL, ROUND), 0.8)
    z0 = T - FACE_D
    body = body - makers.extrude(face, FACE_D + 1.0, z0)
    pic = icon(kind, Q * 0.56)
    moat = pic.offset(1.0, ROUND) - pic.offset(0.15, ROUND)
    tex = (texture(kit.texture, Q, Q, rng) ^ face.offset(-0.7, ROUND)) - pic.offset(1.6, ROUND)
    cuts = U(tex, moat)
    if not cuts.is_empty():
        body = body - makers.extrude(cuts, TEX + 1.0, z0 - TEX)
    picture = makers.soft_extrude(pic, PIP_H, z0, 0.6)
    inner = U(*[q for q in pic.offset(-1.3, ROUND).decompose() if q.area() > 3.0])
    if not inner.is_empty():
        picture = picture + makers.soft_extrude(inner, 0.5, z0 + PIP_H, 0.3)
    return body, picture, (Q, Q, T)


# ----------------------------------------------------------------------------
# The box and lid
# ----------------------------------------------------------------------------
def box_plan(kind, cavity_w, cavity_d):
    """The box's outline round its contents (cavity_w x cavity_d), shaped by the look: a pressed tin with clipped corners,
    a crate with broad chamfers (and corner posts), a stone basin, a planter, or plain rounded. Returns (outline, the
    straight run of each face to put a panel on: (front/back length, side length), corner points for posts)."""
    a, b = cavity_w / 2 + WALL, cavity_d / 2 + WALL
    if kind in ("tin", "crate", "planter"):
        c = {"tin": 9.0, "crate": 7.0, "planter": 4.0}[kind]
        e = c / 2 + 0.6
        A, B = a + e, b + e
        pts = [(-A + c, -B), (A - c, -B), (A, -B + c), (A, B - c), (A - c, B), (-A + c, B), (-A, B - c), (-A, -B + c)]
        cs = soft(poly(pts), 1.2)
        posts = [(sx * (A - c / 2), sy * (B - c / 2), sx, sy) for sx in (-1, 1) for sy in (-1, 1)] if kind != "tin" else []
        return cs, (2 * A - 2 * c - 2, 2 * B - 2 * c - 2), posts
    if kind == "pebble":
        n, kk = 5.0, 1.15
        A, B = a * kk, b * kk
        t = np.linspace(0, 2 * math.pi, 160, endpoint=False)
        pts = [(A * np.sign(math.cos(v)) * abs(math.cos(v)) ** (2 / n), B * np.sign(math.sin(v)) * abs(math.sin(v)) ** (2 / n)) for v in t]
        return poly(pts), (0.0, 0.0), []
    r = 8.0
    return makers.rounded_rect(2 * a, 2 * b, r), (2 * a - 2 * r - 2, 2 * b - 2 * r - 2), []


def _face(cs, place, Wo, Do, w0, w1):
    """A flat shape on one of the box's outside faces (u along the face, v up), made solid from w0 to w1 mm into the wall."""
    slab = cs.extrude(w1 - w0).translate((0, 0, w0 + 0.5))      # (the face is 0.5 mm in from w = 0)
    if place == "front":
        m = np.array([[1, 0, 0, 0], [0, 0, 1, -Do / 2 - 0.5], [0, 1, 0, 0]], dtype=float)
    elif place == "back":
        m = np.array([[-1, 0, 0, 0], [0, 0, -1, Do / 2 + 0.5], [0, 1, 0, 0]], dtype=float)
    elif place == "left":
        m = np.array([[0, 0, 1, -Wo / 2 - 0.5], [-1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    else:
        m = np.array([[0, 0, -1, Wo / 2 + 0.5], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    return slab.transform(m)


def wall_panels(kind, Wo, Do, runs, v0, v1):
    """A sunk panel on each flat outside wall (1.0 mm deep, so a frame stands round it), with the look's pattern standing up
    inside it: broad boards, ribs, dots, scallops, or a plain raised field. Returns (what to cut away, what to put back)."""
    cut, keep = [], []
    for run, place in ((runs[0], "front"), (runs[0], "back"), (runs[1], "left"), (runs[1], "right")):
        u0, u1 = -run / 2 + 2.5, run / 2 - 2.5
        if u1 - u0 < 8 or v1 - v0 < 5:
            continue
        panel = soft(rect(u0, v0, u1, v1), 1.8)
        pat = []
        if kind == "planks":
            n = max(2, round((v1 - v0) / 6.5))
            step = (v1 - v0) / n
            for i in range(n):
                pat.append(rect(u0 - 1, v0 + i * step + 0.6, u1 + 1, v0 + (i + 1) * step - 0.6))
        elif kind == "stripes":
            for u in np.arange(u0 + 3.0, u1 - 1.5, 6.0):
                pat.append(soft(rect(u - 0.8, v0 - 1, u + 0.8, v1 + 1), 0.6))
        elif kind == "dots":
            for j, v in enumerate(np.arange(v0 + 3.0, v1 - 2.0, 5.5)):
                for u in np.arange(u0 + 3.0 + (j % 2) * 3.0, u1 - 2.0, 6.0):
                    pat.append(CS.circle(1.4, 28).translate((u, v)))
        elif kind == "scallops":
            rr = 3.2
            for j, v in enumerate(np.arange(v1, v0, -4.2)):
                for u in np.arange(u0 + (j % 2) * rr, u1 + rr, 2 * rr):
                    ring = CS.circle(rr + 0.6, 36).translate((u, v)) - CS.circle(rr - 0.6, 36).translate((u, v))
                    pat.append(ring ^ rect(u - rr - 1, v - rr - 1, u + rr + 1, v))
        else:
            pat.append(panel.offset(-2.4, ROUND))
        pat = U(*pat) ^ panel.offset(-1.1, ROUND)
        cut.append(_face(panel, place, Wo, Do, -0.5, 1.0))
        if not pat.is_empty():
            keep.append(_face(pat, place, Wo, Do, 0.3, 1.05))
    return makers.union_solids(cut), makers.union_solids(keep)


def thumb_notch(width, depth, top, through=40.0):
    """A U-shaped thumb notch through a wall: `width` across, `depth` down from `top`, round at the bottom. Made lying in x-z
    (across x, through y, centred on y = 0); turn it and move it onto a wall's inside edge."""
    r = width / 2
    u = U(rect(-r, top - depth + r, r, top + 5), CS.circle(r, 40).translate((0, top - depth + r)))
    m = np.array([[1, 0, 0, 0], [0, 0, 1, -through / 2], [0, 1, 0, 0]], dtype=float)
    return u.extrude(through).transform(m)


def lid_field(kind, panel, keep_off):
    """A low pattern on the lid's raised panel round its badge, matching the walls, stopping short of the edges."""
    area = panel.offset(-4.0, ROUND) - keep_off
    b = panel.bounds()
    out = []
    if kind == "planks":
        for y in np.arange(b[1] + 6.5, b[3] - 4.0, 6.5):
            out.append(rect(b[0], y - 0.5, b[2], y + 0.5))
    elif kind == "stripes":
        for x in np.arange(b[0] + 6.0, b[2] - 4.0, 7.0):
            out.append(rect(x - 1.0, b[1], x + 1.0, b[3]))
    elif kind == "dots":
        for j, y in enumerate(np.arange(b[1] + 6.0, b[3] - 4.0, 6.0)):
            for x in np.arange(b[0] + 6.0 + (j % 2) * 3.2, b[2] - 4.0, 6.4):
                out.append(CS.circle(1.2, 24).translate((x, y)))
    elif kind == "scallops":
        rr = 3.4
        for j, y in enumerate(np.arange(b[3] - 5.0, b[1] + 4.0, -4.4)):
            for x in np.arange(b[0] + (j % 2) * rr, b[2] + rr, 2 * rr):
                ring = CS.circle(rr + 0.5, 36).translate((x, y)) - CS.circle(rr - 0.5, 36).translate((x, y))
                out.append(ring ^ rect(x - rr - 1, y - rr - 1, x + rr + 1, y))
    return U(*out) ^ area


def lid_rim(kind, outer):
    """The lid's raised outer rim, with the look's edge: a crimped tin bead, corner bumpers, scalloped bays or a rolled lip.
    Returns (the rim's flat shape, pads standing on it, nicks cut into its top)."""
    rim = outer - outer.offset(-RIM_W, ROUND)
    pads, nicks = CS(), CS()
    if kind == "crimp":
        mid = outer.offset(-RIM_W / 2, ROUND)
        nicks = U(*[stroke([(x + dy * RIM_W, y - dx * RIM_W), (x - dy * RIM_W, y + dx * RIM_W)], 0.9) for x, y, dx, dy in _along_dir(mid, 3.4)]) ^ rim
    elif kind == "scallops":
        bays = U(*[CS.circle(1.7, 24).translate((x, y)) for x, y in _along_closed(outer.offset(-RIM_W, ROUND), 4.6)])
        rim = rim - bays
    elif kind == "bumpers":
        b = outer.bounds()
        pads = U(*[CS.circle(9.0, 40).translate((x, y)) for x in (b[0], b[2]) for y in (b[1], b[3])]) ^ rim
    return rim, pads, nicks


def _along_dir(cs, step):
    """Points every `step` mm round a closed outline, with the way it runs there (dx, dy)."""
    pts = _along_closed(cs, step)
    out = []
    for i, (x, y) in enumerate(pts):
        nx, ny = pts[(i + 1) % len(pts)]
        d = math.hypot(nx - x, ny - y) or 1.0
        out.append((x, y, (nx - x) / d, (ny - y) / d))
    return out


def box_layered(kit, inner_w, inner_d, inner_h, top):
    """A box (centred on x, y; floor at z = 0) shaped by the look, standing on a plinth in the accent colour, with a band
    round its top, sunk panels (or stone strata) on its walls, and its lid. The lid prints the right way up in layers: a
    raised rim with the look's edge, a shadow gap, a raised panel, and the label as a badge sitting in its own pocket. A
    thin collar on the box's rim fits a groove under the lid, so it can't slide off.
    top: {"plaque": accent badge, "words": words colour on it, "wells": cut into the panel, "ridges": accent, "dots": words}"""
    gap = fit_gap(0.1)
    plan = choose(kit.s, "box_plan", kit.look) if kit.s.get("box_plan", "style") != "style" else kit.look.get("box_plan", "rounded")
    cavity = makers.rounded_rect(inner_w, inner_d, 2.0)
    outer, runs, posts = box_plan(plan, inner_w, inner_d)
    b = outer.bounds()
    Wo, Do = b[2] - b[0], b[3] - b[1]
    H = FLOOR + inner_h
    hollow = makers.extrude(cavity, H + COLLAR_H + 1, FLOOR)
    foot = outer.offset(PLINTH_OUT, ROUND)
    plinth = makers.extrude(foot, PLINTH_H) - hollow
    plinth = makers.round_top(plinth, foot - outer.offset(-0.3, ROUND), PLINTH_H, 0.7)
    band_lo = H - BAND_H - BAND_OUT                                # the band round the top: a 45-degree shoulder, then straight
    shoulder = M.batch_hull([makers.extrude(outer, 0.01, band_lo), makers.extrude(outer.offset(BAND_OUT, MITER), 0.01, band_lo + BAND_OUT)])
    band = shoulder + makers.extrude(outer.offset(BAND_OUT, MITER), BAND_H, H - BAND_H)
    body = makers.extrude(outer, H - PLINTH_H, PLINTH_H) + band - hollow
    collar = cavity.offset(COLLAR_T, ROUND) - cavity
    body = makers.round_top(body, outer.offset(BAND_OUT, MITER) - cavity.offset(COLLAR_T + 0.01, ROUND), H, 0.7)
    body = body + makers.soft_extrude(collar, COLLAR_H, H, 0.5)
    v0, v1 = PLINTH_H + 2.5, band_lo - 2.0
    if plan == "pebble":                                          # a stone basin: two strata lines round it instead of panels
        for z in np.linspace(v0, v1, 4)[1:3]:
            body = body - makers.extrude(outer.offset(1.0, ROUND) - outer.offset(-0.7, ROUND), 1.0, z)
    else:
        cut, keep = wall_panels(choose(kit.s, "box_style", kit.look), Wo, Do, runs, v0, v1)
        body = body - cut + (keep ^ makers.extrude(outer.offset(-0.01, MITER), H, 0.0))
    for x, y, sx, sy in posts:                                    # corner posts: standing proud, up to the band's shoulder
        post = (outer.offset(1.1, MITER) - outer.offset(-0.5, MITER)) ^ makers.rounded_rect(9.0, 9.0, 1.0).translate((x + sx * 1.5, y + sy * 1.5))
        body = body + makers.soft_extrude(post, band_lo - PLINTH_H, PLINTH_H, 0.5)
    # the lid
    lid_outer = outer.offset(BAND_OUT, MITER)
    lid = makers.soft_extrude(lid_outer, LID_T, 0.0, 0.6)
    groove = cavity.offset(COLLAR_T + gap, ROUND) - cavity.offset(-gap, ROUND)
    lid = lid - makers.extrude(groove, COLLAR_H + 0.4, -0.01)
    rim, pads, nicks = lid_rim(kit.look.get("lid_edge", "rolled"), lid_outer)
    lid = lid + makers.soft_extrude(rim, RIM_H, LID_T, 0.9 if kit.look.get("lid_edge") == "rolled" else 0.5)
    if not pads.is_empty():
        lid = lid + makers.soft_extrude(pads, 0.8, LID_T + RIM_H, 0.4)
    if not nicks.is_empty():
        lid = lid - makers.extrude(nicks, 1.0, LID_T + RIM_H - 0.45)
    reveal = lid_outer.offset(-RIM_W, ROUND) - lid_outer.offset(-RIM_W - REVEAL_W, ROUND)
    lid = lid - makers.extrude(reveal, 1.0, LID_T - REVEAL_D)
    panel = soft(lid_outer.offset(-RIM_W - REVEAL_W, ROUND), 1.0)
    lid = lid + makers.soft_extrude(panel, PANEL_H, LID_T, 1.0)
    ptop = LID_T + PANEL_H
    parts = []
    if top.get("wells") is not None and not top["wells"].is_empty():
        lid = lid - makers.extrude(top["wells"] ^ panel.offset(-1.5, ROUND), WELL + 1.0, ptop - WELL)
    plaque = top.get("plaque")
    if plaque is not None and not plaque.is_empty():
        plaque = plaque ^ panel.offset(-2.5, ROUND)
        pocket = plaque.offset(POCKET_GAP, ROUND)
        lid = lid - makers.extrude(pocket, POCKET_D + 1.0, ptop - POCKET_D)
        field = lid_field(choose(kit.s, "box_style", kit.look), panel, pocket.offset(3.5, ROUND))
        if not field.is_empty():
            lid = lid + makers.soft_extrude(field, 0.5, ptop, 0.2)
        parts.append(("accent", makers.soft_extrude(plaque, BADGE_T, ptop - POCKET_D, 0.5)))
        words = top.get("words")
        if words is not None and not words.is_empty():
            parts.append(("words", makers.soft_extrude(words ^ plaque.offset(-0.6, ROUND), WORDS, ptop - POCKET_D + BADGE_T, 0.3)))
    for role, key, h in (("accent", "ridges", 0.9), ("words", "dots", 0.8)):
        cs = top.get(key)
        if cs is not None and not cs.is_empty():
            parts.append((role, makers.soft_extrude(cs ^ panel.offset(-1.5, ROUND), h, ptop, 0.3)))
    return {"body": body, "plinth": plinth, "lid": lid, "lid_parts": parts, "outer": (Wo, Do, H), "gap": gap,
            "cavity": cavity, "panel_top": ptop, "lid_w": Wo + 2 * BAND_OUT, "plan": plan}


def plaque_shape(kind, w, h):
    """The label badge's outline: an enamel badge with a scalloped edge, a ticket with scooped corners, a luggage tag, a
    shell cartouche with a scalloped top, a leaf, or a rounded panel."""
    if kind == "ticket":
        base = rect(-w / 2, -h / 2, w / 2, h / 2)
        rr = min(3.4, h * 0.22)
        return soft(base - U(*[CS.circle(rr, 32).translate((sx * w / 2, sy * h / 2)) for sx in (-1, 1) for sy in (-1, 1)]), 0.3)
    if kind == "scalloped":
        rr = 1.8
        core = makers.rounded_rect(w - 2 * rr, h - 2 * rr, min(4.0, h / 2 - rr - 0.1))
        return soft(U(core, *[CS.circle(rr, 24).translate((x, y)) for x, y in _along_closed(core, 2 * rr * 0.92)]), 0.3)
    if kind == "tag":
        c = h * 0.32
        return soft(poly([(-w / 2 + c, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c),
                          (-w / 2, -h / 2 + c)]), 1.2)
    if kind == "shell":                                       # a scallop shell, wide enough at the top for words
        R = w * 0.55
        cy = -h / 2 + h * 0.08
        fan = poly([(0, cy)] + [(R * math.cos(math.radians(b)), cy + h * 0.95 * math.sin(math.radians(b))) for b in np.linspace(14, 166, 60)])
        rim = U(*[CS.circle(h * 0.075, 24).translate((R * 0.97 * math.cos(math.radians(b)), cy + h * 0.92 * math.sin(math.radians(b))))
                  for b in np.linspace(18, 162, 11)])
        ears = soft(rect(-w * 0.16, cy - h * 0.06, w * 0.16, cy + h * 0.1), 1.0)
        return soft(U(fan, rim, ears), 0.5)
    if kind == "cloud":                                       # a puffy cloud badge
        rr = h * 0.2
        core = makers.rounded_rect(w - 2 * rr, h - 2 * rr, min(h / 2 - rr - 0.1, 5.0))
        puffs = [CS.circle(rr * (1.0 + 0.25 * math.sin(i * 1.7)), 32).translate((x, y)) for i, (x, y) in enumerate(_along_closed(core, rr * 1.5))]
        return soft(U(core, *puffs), 0.6)
    if kind == "leaf":
        R = (w * w / 4 + h * h / 4) / h
        lens = CS.circle(R, 160).translate((0, -(R - h / 2))) ^ CS.circle(R, 160).translate((0, R - h / 2))
        return soft(lens ^ rect(-w / 2, -h, w / 2, h), 0.6)
    return makers.rounded_rect(w, h, min(5.0, h / 2 - 0.1))


def label(kit, text, area_w, area_h, motif=True):
    """The lid's label: a badge (accent colour) shaped for the look, with raised words, a little picture, a raised frame and
    rivets (words colour). It sits in its own pocket in the lid, with a shadow gap round it."""
    lines = [ln for ln in str(text).replace("\r", "").split("\n") if ln.strip()]
    if not lines:
        return {}
    words = makers.stacked("\n".join(lines), kit.font, 8.0, 1.5)
    if words.is_empty():
        return {}
    kind = kit.look.get("badge", "rounded")
    if kind in ("shell", "cloud"):                              # these badges carry just the words, big
        motif = False
    grow_w, grow_h = {"leaf": (1.3, 1.65), "tag": (1.1, 1.15), "shell": (1.12, 1.5), "cloud": (1.08, 1.3)}.get(kind, (1.0, 1.0))
    ww, wh = makers.size_of(words)
    room_w, room_h = (area_w - 6.0) / grow_w - 10.0, (area_h - 6.0) / grow_h - 9.0
    pic_w = 0.0
    for _ in range(3):
        sc = min((room_w - pic_w) / ww, room_h / wh, 1.6)
        pic_w = (wh * sc * 1.05 + 4.5) if motif else 0.0
    sc = min((room_w - pic_w) / ww, room_h / wh, 1.6)
    words = makers.centred(words).scale((sc, sc))
    ww, wh = makers.size_of(words)
    parts = [words.translate((pic_w / 2, 0))]
    if motif:
        p = icon(choose(kit.s, "lid_motif", kit.look), wh * 1.05)
        parts.append(p.translate((-(ww + pic_w) / 2 + makers.size_of(p)[0] / 2, 0)))
    words = U(*parts)
    tw, th = makers.size_of(words)
    pw, ph = (tw + 10.0) * grow_w, (th + 9.0) * grow_h
    plaque = plaque_shape(kind, pw, ph)
    frame = plaque.offset(-1.4, ROUND) - plaque.offset(-2.6, ROUND)
    rivets = CS()
    if kind == "tag":
        hole_x = -pw / 2 + ph * 0.42
        plaque = plaque - CS.circle(1.6, 32).translate((hole_x, 0))
        rivets = CS.circle(3.0, 36).translate((hole_x, 0)) - CS.circle(2.1, 36).translate((hole_x, 0))
        words = words.translate((ph * 0.18, 0))
    elif kind == "shell":
        words = words.translate((0, ph * 0.1))
        frame = CS()
    elif kind in ("ticket", "scalloped", "rounded"):
        rivets = U(*[CS.circle(1.2, 24).translate((sx * (pw / 2 - 5.2), 0)) for sx in (-1, 1)])
        if (rivets ^ words.offset(1.0, ROUND)).area() > 0:
            rivets = CS()
    sparks = CS()
    if kind == "cloud":                                       # little sparkle dashes either side, the way a bakery sign has them
        frame = CS()
        for sx in (-1, 1):
            for ang, ln in ((25, 4.0), (0, 5.0), (-25, 4.0)):
                a0 = math.radians(ang)
                x0 = sx * (pw / 2 + 3.0)
                sparks = U(sparks, stroke([(x0, ph * 0.12 * math.sin(a0) * 3), (x0 + sx * ln * math.cos(a0), ph * 0.12 * math.sin(a0) * 3 + ln * math.sin(a0))], 1.6))
    return {"plaque": plaque, "words": U(words, frame, rivets), "sparks": sparks, "letter": 8.0 * sc}


# ----------------------------------------------------------------------------
# The target look (ChatGPT's pictures, research/games-target-*.jpg): cookie dominoes, pebble tiles, carved pieces, and the
# tin, crate and rock boxes
# ----------------------------------------------------------------------------
def soft_level(H, r, d):
    """How high the top of a soft_extrude(…, H, soft=r) is at `d` mm in from its edge."""
    if d >= r:
        return H
    a = math.acos(max(-1.0, min(1.0, 1.0 - d / r)))
    return H - r + r * math.sin(a)


def kiss(radius, height):
    """A chocolate drop standing up: a round foot, a swelling side and a soft point."""
    pts = [(0.0, 0.0), (radius, 0.0), (radius * 0.98, height * 0.12), (radius * 0.8, height * 0.36), (radius * 0.52, height * 0.6),
           (radius * 0.27, height * 0.82), (radius * 0.1, height * 0.96), (0.0, height)]
    return M.revolve(CS([pts]), 40)


def cookie_domino(kit, a, b, rng):
    """A domino that looks like a chunky baked cookie bar: a puffy, lumpy top with a few cracks, a baked crease across the
    middle, and chocolate drops standing up as the pips (in the second colour)."""
    k = kit.k
    W, L, T = 22.0 * k, 44.0 * k, 8.0 * k
    out = outline("biscuit", L, W, rng)
    base_h = T - 1.1
    body = makers.soft_extrude(out, base_h, 0.0, 2.6)
    spots = []
    pitch = W * 0.27
    for half, n in ((-1, a), (1, b)):
        cx = half * L / 4
        for gx, gy in SPOTS[n]:
            spots.append((cx + gx * pitch + rng.uniform(-0.3, 0.3), gy * pitch + rng.uniform(-0.3, 0.3)))
    drop_r = W * 0.12
    keep_off = U(*[CS.circle(drop_r + 0.6, 24).translate(p) for p in spots]) if spots else CS()
    crease = soft(rect(-0.8, -W / 2 + 3.0, 0.8, W / 2 - 3.0), 0.7)
    inside = out.offset(-2.6, ROUND)
    lumps = []                                                  # smooth domes of dough, half sunk into the top
    for _ in range(int(L * W / 22)):
        x, y = rng.uniform(-L / 2 + 3, L / 2 - 3), rng.uniform(-W / 2 + 3, W / 2 - 3)
        if abs(x) < 2.2:                                        # (not over the crease)
            continue
        r = rng.uniform(2.0, 3.6)
        h = rng.uniform(0.6, 1.2)
        sq = rng.uniform(0.7, 1.0)
        lumps.append(M.sphere(r, 24).scale((1.0, sq, 2.2 * h / r)).rotate((0, 0, rng.uniform(0, 180))).translate((x, y, base_h + h - 2.2 * h)))
    if lumps:
        body = body + (makers.union_solids(lumps) ^ makers.extrude(inside, 10.0, 0.0))
    cracks = []
    for _ in range(int(L * W / 160)):
        x, y = rng.uniform(-L / 2 + 4, L / 2 - 4), rng.uniform(-W / 2 + 4, W / 2 - 4)
        ang = rng.uniform(0, math.pi)
        pts = [(x, y)]
        for _ in range(3):
            ang += rng.uniform(-0.8, 0.8)
            x, y = x + 1.6 * math.cos(ang), y + 1.6 * math.sin(ang)
            pts.append((x, y))
        cracks.append(stroke(pts, 0.5))
    cut = (U(*cracks) ^ inside) - keep_off
    if not cut.is_empty():
        body = body - makers.extrude(cut, 3.0, base_h - 0.4)
    body = body - makers.extrude(crease, 3.0, base_h - 0.9)
    drops = [kiss(drop_r, W * 0.17).translate((x, y, base_h - 0.3)) for x, y in spots]
    pips = makers.union_solids(drops) if drops else M()
    if spots:                                                   # each drop sits in a little round seat pressed into the dough
        body = body - makers.extrude(U(*[CS.circle(drop_r + 0.25, 32).translate(p_) for p_ in spots]), 10.0, base_h - 0.3)
    return body, pips, M(), (L, W, T)


def pebble_outline(Q, rng):
    """A smooth, uneven pebble about Q mm across."""
    ph = [rng.uniform(0, 6.3) for _ in range(3)]
    amp = [rng.uniform(0.04, 0.08), rng.uniform(0.02, 0.05), rng.uniform(0.0, 0.03)]
    pts = []
    for t in np.linspace(0, 2 * math.pi, 120, endpoint=False):
        r = 1.0 + amp[0] * math.sin(2 * t + ph[0]) + amp[1] * math.sin(3 * t + ph[1]) + amp[2] * math.sin(5 * t + ph[2])
        pts.append((r * math.cos(t), r * math.sin(t) * 0.88))
    cs = poly(pts)
    w, h = makers.size_of(cs)
    return makers.centred(cs).scale((Q / w, Q * 0.86 / h))


def pebble_tile(kit, kind, rng):
    """A memory tile like a smooth beach pebble: an uneven outline, a domed top, and a chunky sea creature standing up on it
    with carved detail. The back is flat and plain."""
    k = kit.k
    Q, T = 31.0 * k, 5.6 * k
    out = pebble_outline(Q, rng)
    body = makers.soft_extrude(out, T, 0.0, 2.8)
    pic = icon(kind, Q * 0.55)
    b = out.bounds()
    pic = pic.translate(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    top = T - 0.25
    picture = makers.soft_extrude(pic, 1.6, top, 0.5)
    detail = icon_detail(kind, Q * 0.55)
    if not detail.is_empty():
        picture = picture - makers.extrude(detail.translate(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)), 2.0, top + 1.6 - 0.55)
    body = body - makers.extrude(pic.offset(0.05, ROUND), 2.0, top)
    return body, picture, (Q, Q, T)


def piece(kit, kind, size, t):
    """A game piece: a chunky, toylike shape with soft moulded edges and carved detail (an elephant's ear, eye and toes;
    a turtle's shell), or a raised badge on top when the shape has no detail of its own."""
    cs = icon(kind, size)
    d = size * (0.07 if kind == "paw" else 0.03)
    cs = biggest(cs.offset(d, ROUND).offset(-d, ROUND))         # a paw's toes join its pad, so a piece is one piece
    body = makers.soft_extrude(cs, t, 0.0, 1.6)
    detail = icon_detail(kind, size) ^ cs.offset(-1.0, ROUND)
    if not detail.is_empty():
        body = body - makers.extrude(detail, 2.0, t - 0.7)
    else:
        badge = U(*[q for q in cs.offset(-2.2, ROUND).decompose() if q.area() > 4.0])
        if not badge.is_empty():
            body = body - makers.extrude(badge.offset(0.6, ROUND) - badge, 2.0, t - 0.6)     # a carved line round a raised middle
    return body, cs


def _cavity_and_collar(iw, idp, H):
    cavity = makers.rounded_rect(iw, idp, 2.0)
    hollow = makers.extrude(cavity, H + COLLAR_H + 1, FLOOR)
    collar = makers.soft_extrude(cavity.offset(COLLAR_T, ROUND) - cavity, COLLAR_H, H, 0.5)
    return cavity, hollow, collar


def _groove(cavity, gap):
    return makers.extrude(cavity.offset(COLLAR_T + gap, ROUND) - cavity.offset(-gap, ROUND), COLLAR_H + 0.4, -0.01)


def _badge_on(top, z, flat, badge_role):
    """The label badge (and its words) standing on a lid at height z, kept inside `flat`. Returns [(role, solid)]."""
    parts = []
    plaque = top.get("plaque")
    if plaque is None or plaque.is_empty():
        return parts
    plaque = plaque ^ flat
    parts.append((badge_role, makers.soft_extrude(plaque, 1.6, z, 0.6)))
    words = top.get("words")
    if words is not None and not words.is_empty():
        parts.append(("words", makers.soft_extrude(words ^ plaque.offset(-0.5, ROUND), 0.8, z + 1.6, 0.3)))
    sparks = top.get("sparks")
    if sparks is not None and not sparks.is_empty():
        parts.append((badge_role, makers.soft_extrude((sparks ^ flat) - plaque.offset(0.3, ROUND), 0.9, z, 0.4)))
    return parts


def box_tin(kit, iw, idp, ih, top, gap):
    """A biscuit tin: very rounded, smooth walls with a rolled bead round the top, and a domed lid with a crimped edge of
    little beads and a big cloud label standing on it."""
    H = FLOOR + ih
    cavity, hollow, collar = _cavity_and_collar(iw, idp, H)
    W0, D0 = iw + 2 * (WALL + 3.0), idp + 2 * (WALL + 3.0)
    outer = makers.rounded_rect(W0, D0, min(W0, D0) * 0.3)
    body = makers.extrude(outer, H)
    zb = H - 5.0
    bead = (M.batch_hull([makers.extrude(outer, 0.01, zb), makers.extrude(outer.offset(1.0, ROUND), 0.01, zb + 1.0)]) +
            makers.extrude(outer.offset(1.0, ROUND), 0.8, zb + 1.0) +
            M.batch_hull([makers.extrude(outer.offset(1.0, ROUND), 0.01, zb + 1.8), makers.extrude(outer, 0.01, zb + 2.8)]))
    foot = M.batch_hull([makers.extrude(outer.offset(0.8, ROUND), 1.2, 0.0), makers.extrude(outer, 0.01, 2.0)])
    body = body + bead + foot - hollow
    body = makers.round_top(body, outer - cavity.offset(COLLAR_T + 0.01, ROUND), H, 1.0) + collar
    extras = []
    # the lid: a dome with beads round its edge
    lid_h, r = 7.0, 4.6
    lid = makers.soft_extrude(outer, lid_h, 0.0, r) - _groove(cavity, gap)
    beads = []
    d = 1.7
    zt = soft_level(lid_h, r, d)
    for x, y in _along_closed(outer.offset(-d, ROUND), 3.8):
        beads.append(M.sphere(1.25, 20).translate((x, y, zt - 0.45)))
    lid = lid + makers.union_solids(beads)
    flat = outer.offset(-r - 0.5, ROUND)
    parts = []
    if top.get("wells") is not None:
        lid = lid - makers.extrude(top["wells"] ^ flat, WELL + 1.0, lid_h - WELL)
        for role, key in (("accent", "ridges"), ("words", "dots")):
            if top.get(key) is not None and not top[key].is_empty():
                parts.append((role, makers.soft_extrude(top[key] ^ flat, 0.9, lid_h, 0.3)))
    parts += _badge_on(top, lid_h, flat, "tile")
    b = outer.bounds()
    return {"body": body, "extras": extras, "lid": lid, "lid_parts": parts, "outer": (b[2] - b[0], b[3] - b[1], H),
            "cavity": cavity, "panel_top": lid_h, "lid_w": b[2] - b[0], "gap": gap, "flat": flat}


def box_crate(kit, iw, idp, ih, top, gap):
    """A travel crate: square corner posts with rivets, plank lines and a crossed brace on each side, orange rails round the
    top, and a luggage tag on the front. Its lid has orange rails round the edge, raised corner caps with rivets, and (for
    noughts and crosses) deep squares to play in."""
    H = FLOOR + ih
    cavity, hollow, collar = _cavity_and_collar(iw, idp, H)
    m = 2.0
    W0, D0 = iw + 2 * (WALL + m), idp + 2 * (WALL + m)
    outer = makers.rounded_rect(W0, D0, 1.5)
    P, OUT = 9.0, 1.6                                          # corner posts: this square, standing this far out
    def post(sx, sy):                                          # flat faces (so the rivets sit exactly on them), clipped corners
        x0, x1 = sorted((sx * (W0 / 2 + OUT), sx * (W0 / 2 + OUT - P)))
        y0, y1 = sorted((sy * (D0 / 2 + OUT), sy * (D0 / 2 + OUT - P)))
        c_ = 1.0
        return poly([(x0 + c_, y0), (x1 - c_, y0), (x1, y0 + c_), (x1, y1 - c_), (x1 - c_, y1), (x0 + c_, y1), (x0, y1 - c_), (x0, y0 + c_)])
    posts_cs = U(*[post(sx, sy) for sx in (-1, 1) for sy in (-1, 1)])
    body = makers.extrude(outer, H) + makers.extrude(posts_cs, H)
    runs = (W0 - 2 * (P - OUT) - 1.0, D0 - 2 * (P - OUT) - 1.0)
    planks, braces = [], []
    for run, place in ((runs[0], "front"), (runs[0], "back"), (runs[1], "left"), (runs[1], "right")):
        u0, u1 = -run / 2, run / 2
        lines = U(*[rect(u0, v - 0.45, u1, v + 0.45) for v in np.arange(3.0, H - 4.0, 6.0)])
        planks.append(_face(lines, place, W0, D0, -0.5, 0.6))
        v0, v1 = 2.0, H - 5.0
        brace = U(stroke([(u0 + 2.5, v0 + 1.5), (u1 - 2.5, v1 - 1.5)], 3.0), stroke([(u0 + 2.5, v1 - 1.5), (u1 - 2.5, v0 + 1.5)], 3.0))
        brace = brace ^ rect(u0 + 0.8, v0, u1 - 0.8, v1)
        braces.append(_face(brace, place, W0, D0, -0.9, 0.3))
    body = body - makers.union_solids(planks) + makers.union_solids(braces) - hollow
    body = makers.round_top(body, outer - cavity.offset(COLLAR_T + 0.01, ROUND), H, 0.5) + collar
    rail = (body - makers.extrude(posts_cs, H + 5, -1)) ^ makers.extrude(outer.offset(3, MITER), 3.6, H - 3.6)
    body = body - rail
    rivets = []
    face_x, face_y = W0 / 2 + OUT, D0 / 2 + OUT
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (face_x - P / 2), sy * (face_y - P / 2)
            for z in (4.0, H - 6.0):
                rod = M.cylinder(1.0, 1.25, 1.25, 20)
                rivets.append(rod.rotate((0, 90, 0)).translate((face_x if sx > 0 else -face_x - 1.0, cy, z)))
                rivets.append(rod.rotate((-90, 0, 0)).translate((cx, face_y if sy > 0 else -face_y - 1.0, z)))
    tag_w, tag_h = min(32.0, W0 * 0.4), min(16.0, H * 0.5)
    tag = plaque_shape("tag", tag_w, tag_h) - CS.circle(1.4, 24).translate((-tag_w / 2 + tag_h * 0.4, 0))
    tag_face = tag.translate((0, H * 0.42))
    body = body - _face(tag_face.offset(0.6, ROUND), "front", W0, D0, -2.5, 0.0)
    extras = [("accent", rail), ("accent", makers.union_solids(rivets)), ("tile", _face(tag_face, "front", W0, D0, -1.3, 0.0))]
    words = text2d.text_shape(kit.look.get("set_name", ""), kit.font, 4.0)
    if not words.is_empty():
        ww, wh = makers.size_of(words)
        sc = min(1.0, (tag_w - tag_h * 0.8 - 4) / ww, (tag_h - 5) / wh)
        words = makers.centred(words).scale((sc, sc)).translate((tag_h * 0.2, H * 0.42))
        extras.append(("words", _face(words, "front", W0, D0, -2.0, -1.3)))
    # the lid
    lid_outer = U(outer, posts_cs)
    plate = 5.4
    lid = makers.soft_extrude(lid_outer, plate, 0.0, 0.6) - _groove(cavity, gap)
    rail_w = 4.5
    rails = (outer.offset(OUT, MITER) - outer.offset(OUT - rail_w, MITER)) - posts_cs
    caps = posts_cs
    parts = [("accent", makers.soft_extrude(rails, 1.6, plate, 0.5))]
    lid = lid + makers.soft_extrude(caps, 2.4, plate, 0.6)
    lid_rivets = [M.cylinder(0.7, 1.3, 1.3, 20).translate((sx * (W0 / 2 + OUT - P / 2), sy * (D0 / 2 + OUT - P / 2), plate + 2.4))
                  for sx in (-1, 1) for sy in (-1, 1)]
    parts.append(("accent", makers.union_solids(lid_rivets)))
    flat = outer.offset(OUT - rail_w - 0.6, MITER)
    if top.get("wells") is not None:
        lid = lid - makers.extrude(top["wells"] ^ flat, 2.4 + 1.0, plate - 2.4)
    parts += _badge_on(top, plate, flat.offset(-2.0, ROUND), "tile")
    b = lid_outer.bounds()
    return {"body": body, "extras": extras, "lid": lid, "lid_parts": parts, "outer": (b[2] - b[0], b[3] - b[1], H),
            "cavity": cavity, "panel_top": plate, "well": 2.4, "lid_w": b[2] - b[0], "gap": gap, "flat": flat}


def _ring(A, B, n, scale, turn, rng_vals, z):
    pts = []
    for i in range(n):
        t = 2 * math.pi * (i + turn) / n
        r = scale * rng_vals[i % len(rng_vals)]
        c, s_ = math.cos(t), math.sin(t)
        x = A * np.sign(c) * abs(c) ** 0.5 * r
        y = B * np.sign(s_) * abs(s_) ** 0.5 * r
        pts.append((x, y, z))
    return pts


def box_rock(kit, iw, idp, ih, top, gap):
    """A rock-pool stone: a chunky faceted pot with a coral band round its foot, and a faceted lid with a flat top for its
    shell label."""
    H = FLOOR + ih
    cavity, hollow, collar = _cavity_and_collar(iw, idp, H)
    rng = random.Random(11)
    A, B = (iw / 2 + WALL + 2.5) * 1.12, (idp / 2 + WALL + 2.5) * 1.12
    n = 11
    vals = [rng.uniform(0.96, 1.05) for _ in range(n)]
    pts = _ring(A, B, n, 0.97, 0.0, vals, 0.0) + _ring(A, B, n, 1.04, 0.5, vals[::-1], H * 0.5) + _ring(A, B, n, 1.0, 0.0, vals, H)
    pot = M.hull_points(pts)
    body = pot - hollow
    top_cs = pot.slice(H - 0.01)
    body = body + collar
    band = body ^ makers.extrude(top_cs.offset(20, MITER), 6.0, -0.5)
    body = body - band
    extras = [("accent", band)]
    lid_pts = _ring(A, B, n, 1.0, 0.0, vals, 0.0) + _ring(A, B, n, 0.95, 0.5, vals[::-1], 4.0) + _ring(A, B, n, 0.76, 0.0, vals, 8.5)
    lid = M.hull_points(lid_pts) - _groove(cavity, gap)
    lid_top = 8.5
    flat = M.hull_points(lid_pts).slice(lid_top - 0.05).offset(-1.2, ROUND)
    parts = _badge_on(top, lid_top, flat, "accent")
    if top.get("wells") is not None:
        lid = lid - makers.extrude(top["wells"] ^ flat, WELL + 1.0, lid_top - WELL)
    b = top_cs.bounds()
    return {"body": body, "extras": extras, "lid": lid, "lid_parts": parts, "outer": (b[2] - b[0], b[3] - b[1], H),
            "cavity": cavity, "panel_top": lid_top, "lid_w": b[2] - b[0], "gap": gap, "flat": flat}


def box_and_lid(kit, inner_w, inner_d, inner_h, top):
    """The box and lid for the look's box shape. Returns {"body", "extras": [(role, solid)], "lid", "lid_parts": [(role,
    solid)], "outer", "cavity", "panel_top", "lid_w", "gap", "flat"}."""
    gap = fit_gap(0.1)
    plan = kit.s.get("box_plan", "style")
    plan = kit.look.get("box_plan", "rounded") if plan == "style" else plan
    if plan == "tin":
        return box_tin(kit, inner_w, inner_d, inner_h, top, gap)
    if plan == "crate":
        return box_crate(kit, inner_w, inner_d, inner_h, top, gap)
    if plan in ("rock", "pebble"):
        return box_rock(kit, inner_w, inner_d, inner_h, top, gap)
    got = box_layered(kit, inner_w, inner_d, inner_h, top)
    return {"body": got["body"], "extras": [("accent", got["plinth"])], "lid": got["lid"], "lid_parts": got["lid_parts"],
            "outer": got["outer"], "cavity": got["cavity"], "panel_top": got["panel_top"], "lid_w": got["lid_w"], "gap": got["gap"]}


def cut_box(box, solid):
    """Cut something (a thumb notch) out of the box and everything on it."""
    box["body"] = box["body"] - solid
    box["extras"] = [(role, sol - solid) for role, sol in box["extras"]]


# ----------------------------------------------------------------------------
# The games
# ----------------------------------------------------------------------------
def dominoes(kit, rng):
    """The tiles, and how they pack: lying face up, long side front to back, in two rows, in layers."""
    top = 6 if kit.s["dom_set"] == "double_six" else 3
    tiles = [(a, b) for a in range(top + 1) for b in range(a, top + 1)]
    made = []
    for a, b in tiles:
        made.append(((a, b),) + domino(kit, a, b, rng))
    L, W, T = made[0][4]
    tt = max(sol.bounding_box()[5] for m_ in made for sol in (m_[1], m_[2]) if not sol.is_empty()) + 0.3
    cols = 7 if len(tiles) > 14 else 5
    layers = math.ceil(len(tiles) / (2 * cols))
    inner_w = cols * (W + 1.0) + 1.0
    inner_d = 2 * (L + 1.0) + 1.0
    inner_h = layers * tt + CLEAR
    return tiles, made, (inner_w, inner_d, inner_h, cols, layers, tt)


def gameset(s, output, folder=None, bed=None):
    from . import project
    made = Made()
    bed = bed or (256.0, 256.0, 256.0)
    look = style(s["style"])
    kit = Kit(s, look)
    rng = random.Random(7)
    sl = kit.slots
    items = []
    shown = []
    game = s["game"]
    game_name = {"dominoes": "Dominoes", "noughts": "Noughts & Crosses", "memory": "Memory"}[game]
    words = (s.get("label") or "").strip() or f"{look['set_name']}\n{game_name}"

    if game == "dominoes":
        tiles, pieces, (iw, idp, ih, cols, layers, tt) = dominoes(kit, rng)
        L, W, T = pieces[0][4]
        lab = label(kit, words, iw + 2 * WALL - 8, idp + 2 * WALL - 8)
        box = box_and_lid(kit, iw, idp, ih, lab)
        Wo, Do, H = box["outer"]
        notch = thumb_notch(18.0 * kit.k, min(H - FLOOR - 1.5, tt * 1.3 + COLLAR_H + 1), H + COLLAR_H + 1)
        for sy in (-1, 1):                                      # thumb notches in the middle of the two long walls
            cut_box(box, notch.translate((0, sy * idp / 2, 0)))
        for (a, b), tile, pips, line, _ in pieces:
            name = f"Domino {a}-{b}"
            items.append({"id": name, "solids": [tile], "qty": 1,
                          "colored": [(sl["tile"], tile)] + [(sl["pip"], pips)] * (not pips.is_empty()) + [(sl["accent"], line)] * (not line.is_empty())})
        # the 3D view: the top layer lying face up in the box, the lid beside it, and a game going on in front
        pitch = W + 1.0
        top_layer = pieces[-2 * cols:]
        for n, (ab, tile, pips, line, _) in enumerate(top_layer):
            col, row = n % cols, n // cols
            x = -iw / 2 + 1.0 + pitch * col + pitch / 2 - 0.5
            y = (row - 0.5) * (L + 1.0)
            for slot, sol in ((sl["tile"], tile), (sl["pip"], pips), (sl["accent"], line)):
                if not sol.is_empty():
                    shown.append((slot, sol.rotate((0, 0, 90)).translate((x, y, FLOOR + 0.1 + (layers - 1) * tt)), "Domino"))
        chain = ([((2, 6), 0), ((6, 6), 90), ((3, 6), 180), ((3, 5), 0), ((1, 5), 180)] if (6, 6) in tiles else
                 [((1, 3), 0), ((3, 3), 90), ((2, 3), 180), ((0, 2), 180)])
        x = -Wo / 2 - 6
        for ab, turn in chain:
            tile, pips, line = next((p[1], p[2], p[3]) for p in pieces if p[0] == ab)
            span = W if turn == 90 else L
            x += span / 2
            for slot, sol in ((sl["tile"], tile), (sl["pip"], pips), (sl["accent"], line)):
                if not sol.is_empty():
                    shown.append((slot, sol.rotate((0, 0, turn)).translate((x, -Do / 2 - L / 2 - 16, 0)), "Domino"))
            x += span / 2 + 0.8
        made.notes.append(f"A {'double-six set of 28' if len(tiles) == 28 else 'double-three set of 10'} dominoes, "
                          f"{L:.0f} x {W:.0f} x {T:.0f} mm. They lie face up in the box, in two rows of {cols}"
                          + (f", {layers} layers deep." if layers > 1 else "."))
    elif game == "noughts":
        k = kit.k
        cell = 30.0 * k
        si = 3 * cell + 6.0
        size = min(si / 3 - 4.5, cell - 5.5)
        pt = 8.0 * k
        for kind in (kit.piece_a, kit.piece_b):                  # tall shapes (a tree) get smaller so they fit the pocket rows
            w_, h_ = makers.size_of(icon(kind, size))
            size = min(size, size * (si / 3 - 4.5) / max(w_, 1e-6), size * (si / 4 - 3.0) / max(h_, 1e-6))
        from_models = s.get("pieces_from") == "models"
        if from_models:                                          # the pieces are your own models from pictures
            from . import finishing
            try:
                pa = finishing.model_piece(s["model_a"], folder, size, 1.4 * size)
                pb = finishing.model_piece(s["model_b"], folder, size, 1.4 * size)
            except (ValueError, repair.RepairFailed) as e:
                made.warnings.append(str(e))
                return made
            csa, csb = pa.project(), pb.project()
            pt = max(pa.bounding_box()[5], pb.bounding_box()[5], pt)
            kit.piece_a, kit.piece_b = "first piece", "second piece"
        else:
            pa, csa = piece(kit, kit.piece_a, size, pt)
            pb, csb = piece(kit, kit.piece_b, size, pt)
        depth = pt - 1.6
        ih = depth + 1.6 + CLEAR
        plan = kit.look.get("box_plan", "rounded") if kit.s.get("box_plan", "style") == "style" else kit.s["box_plan"]
        if plan in ("crate", "rock", "pebble", "tin"):
            ih = max(ih, 20.0 * k)                              # a crate (or tin, or pot) deep enough to look like one
        block = FLOOR + ih - 1.6 - CLEAR                        # the pockets sit near the top, on a solid block
        grid_w = 3 * cell
        wells = U(*[makers.rounded_rect(cell - 3.6, cell - 3.6, 4.5).translate((cx * cell, cy * cell)) for cx in (-1, 0, 1) for cy in (-1, 0, 1)])
        ridges = U(*[rect(x - 0.7, -grid_w / 2 + 3, x + 0.7, grid_w / 2 - 3) for x in (-cell / 2, cell / 2)],
                   *[rect(-grid_w / 2 + 3, y - 0.7, grid_w / 2 - 3, y + 0.7) for y in (-cell / 2, cell / 2)])
        dots = U(*[CS.circle(0.9, 20).translate((sx * cell / 2, sy * cell / 2)) for sx in (-1, 1) for sy in (-1, 1)])
        box = box_and_lid(kit, si, si, ih, {"wells": wells, "ridges": soft(ridges, 0.6) - dots.offset(0.4, ROUND), "dots": dots})
        Wo, Do, H = box["outer"]
        body = box["body"] + makers.extrude(box["cavity"], block - FLOOR, FLOOR)
        spots = []                                              # three across, four down: the pieces can be big
        for row in range(4):
            for col in range(3):
                spots.append(((col - 1) * si / 3, (1.5 - row) * si / 4))
        a_spots = spots[0:3] + [spots[3], spots[5]]
        b_spots = spots[9:12] + [spots[6], spots[8]]
        loose = 0.4
        for (x, y) in a_spots:
            body = body - makers.extrude(outer_only(csa).offset(loose, ROUND).translate((x, y)), depth + 1, block - depth)
        for (x, y) in b_spots:
            body = body - makers.extrude(outer_only(csb).offset(loose, ROUND).translate((x, y)), depth + 1, block - depth)
        scoop = makers.extrude(makers.rounded_rect(si / 3 - 8, si / 2 - 8, 6.0), depth + 1, block - depth + 1.2)
        body = body - scoop.translate((0, 0, 0))
        box["body"] = body
        items.append({"id": f"Piece: {kit.piece_a}", "solids": [pa], "qty": 5, "colored": [(sl["tile"], pa)]})
        items.append({"id": f"Piece: {kit.piece_b}", "solids": [pb], "qty": 5, "colored": [(sl["pip"], pb)]})
        # the 3D view: pieces in their pockets, and a game going on on the lid beside the box
        for (x, y) in a_spots[1:]:
            shown.append((sl["tile"], pa.translate((x, y, block - depth)), "Piece"))
        for (x, y) in b_spots[2:]:
            shown.append((sl["pip"], pb.translate((x, y, block - depth)), "Piece"))
        game_on = [((-1, 1), "a"), ((0, 0), "b"), ((1, 1), "a"), ((1, -1), "b")]
        box["game_on"] = [(sl["tile"] if w == "a" else sl["pip"], (pa if w == "a" else pb).translate((cx * cell, cy * cell, 0)))
                          for (cx, cy), w in game_on]
        made.notes.append(f"Noughts and crosses: the lid's top is the board. Five {kit.piece_a}s and five {kit.piece_b}s, "
                          f"{size:.0f} mm across, store in their own pockets in the box ({loose:g} mm of room all round)."
                          + (" The pieces are your own models, each cut flat underneath, and the pockets are their own shapes."
                             if from_models else ""))
    else:
        n_pairs = int(s["pairs"])
        pics = []
        for kind in list(dict.fromkeys(look.get("memory", []))) + POOL:
            if kind not in pics:
                pics.append(kind)
        pics = pics[:n_pairs]
        tiles = [(kind,) + memory_tile(kit, kind, rng) for kind in pics]
        Q, _, T = tiles[0][3]
        TT = max(max(t_[1].bounding_box()[5], t_[2].bounding_box()[5]) for t_ in tiles) + 0.2      # a tile and its picture
        count = 2 * n_pairs
        cols, rows = (2, 2) if count <= 16 else (3, 2)
        stack = math.ceil(count / (cols * rows))
        slack = 0.5
        divider = 1.6
        pocket = Q + 2 * slack
        iw = cols * pocket + (cols - 1) * divider
        idp = rows * pocket + (rows - 1) * divider
        ih = stack * TT + 0.6 + CLEAR
        lab = label(kit, words, iw + 2 * WALL - 8, idp + 2 * WALL - 8)
        box = box_and_lid(kit, iw, idp, ih, lab)
        Wo, Do, H = box["outer"]
        body = box["body"]
        wall_h = stack * TT * 0.7
        plan = kit.look.get("box_plan", "rounded") if kit.s.get("box_plan", "style") == "style" else kit.s["box_plan"]
        rock = plan in ("rock", "pebble")                       # a rock pot is an open bowl: no walls between the stacks, no notches
        for c in (range(1, cols) if not rock else []):
            x = -iw / 2 + c * pocket + (c - 0.5) * divider
            body = body + makers.extrude(rect(x - divider / 2, -idp / 2, x + divider / 2, idp / 2), wall_h, FLOOR)
        for r_ in (range(1, rows) if not rock else []):
            y = -idp / 2 + r_ * pocket + (r_ - 0.5) * divider
            body = body + makers.extrude(rect(-iw / 2, y - divider / 2, iw / 2, y + divider / 2), wall_h, FLOOR)
        notch = thumb_notch(14.0 * kit.k, (H - FLOOR) * 0.55 + COLLAR_H + 1, H + COLLAR_H + 1)
        for c in (range(cols) if not rock else []):
            x = -iw / 2 + pocket / 2 + c * (pocket + divider)
            for sy in (-1, 1):
                body = body - notch.translate((x, sy * idp / 2, 0))
                box["extras"] = [(r_, q - notch.translate((x, sy * idp / 2, 0))) for r_, q in box["extras"]]
        box["body"] = body
        for kind, tile, pic, _ in tiles:
            items.append({"id": f"Memory tile: {kind}", "solids": [tile], "qty": 2, "colored": [(sl["tile"], tile), (sl["pip"], pic)]})
        # a game going on in front: most tiles face down, one pair found, one tile just turned over
        face_up = {0: tiles[0], 1: tiles[0], 6: tiles[1]}
        for n in range(8):
            x = -Wo / 2 + Q / 2 + (n % 4) * (Q + 7)
            y = -Do / 2 - Q / 2 - 14 - (n // 4) * (Q + 7)
            if n in face_up:
                kind, tile, pic, _ = face_up[n]
                shown += [(sl["tile"], tile.translate((x, y, 0)), "Memory tile"), (sl["pip"], pic.translate((x, y, 0)), "Memory tile")]
            else:
                shown.append((sl["tile"], tiles[2][1].rotate((180, 0, 0)).translate((x, y, T)), "Memory tile"))
        made.notes.append(f"Memory: {n_pairs} pairs ({count} tiles, {Q:.0f} mm square), each with a raised picture in the second "
                          f"colour and a plain back. They store in {cols * rows} stacks of {stack} in the box.")

    # box and lid as items, and in the 3D view
    Wo, Do, H = box["outer"]
    lid_parts = [(sl["box"], box["lid"])] + [(sl[role], sol) for role, sol in box["lid_parts"]]
    box_parts = [(sl["box"], makers.drop_specks(box["body"], 1.0))] + [(sl[r_], makers.drop_specks(q, 0.2)) for r_, q in box["extras"] if not q.is_empty()]
    items.append({"id": "Box", "solids": [sol for _, sol in box_parts], "qty": 1, "colored": box_parts})
    items.append({"id": "Lid", "solids": [sol for _, sol in lid_parts], "qty": 1, "colored": lid_parts})
    for slot, sol in box_parts:
        shown.append((slot, sol, "Box"))
    made.lid_shift = (Wo / 2 + box["lid_w"] / 2 + 14, 0.0, 0.0)     # where the lid is shown, beside the box (for the checks)
    for slot, sol in lid_parts:
        shown.append((slot, sol.translate(made.lid_shift), "Lid"))
    for slot, sol in box.get("game_on", []):
        shown.append((slot, sol.translate((Wo / 2 + box["lid_w"] / 2 + 14, 0, box["panel_top"] - box.get("well", WELL))), "Piece"))

    plates = project.pack(items, bed)
    made.plates = []
    for n, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    made.preview = shown
    made.view = 0.55
    made.palette = palette(s, look)
    made.notes.append(f"The box is {Wo:.0f} x {Do:.0f} x {H:.0f} mm, standing on a plinth in the accent colour, with sunk panels "
                      "on its walls. The lid prints the right way up in layers (a raised rim, a shadow gap, a raised panel, and "
                      f"the label as a badge in its own pocket); a thin collar on the box's rim fits a groove under the lid with {box['gap']:.2f} mm of air each side (your push-fit "
                      "gap plus 0.1), so it can't slide off. The colours change at set heights (plinth, plaque, words), so a filament "
                      "swapper or a few pauses do it.")
    made.notes.append(f"Look: {look['name']} ({look.get('theme', '')}).")
    if game != "noughts" and lab and lab.get("letter", 9) < 4.0:
        made.warnings.append("The words on the lid come out small. Use fewer words for a clearer label.")
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. Pick a smaller size.")
    made.extra_files.append(("how_to_play.txt", rules(game, kit, look).encode("utf-8"), "how to play"))
    return made


def palette(s, look):
    out = [None] * 8
    for key in ("tile", "pip", "accent", "box", "words"):
        n = int(s[key + "_slot"]) - 1
        if out[n] is None:
            out[n] = look[key]["hex"].lower()
    from . import colors
    return [c or colors.SLOT_COLORS[i] for i, c in enumerate(out)]


def rules(game, kit, look) -> str:
    if game == "dominoes":
        body = ["DOMINOES (the classic block game, 2 to 4 players)", "",
                "1. Turn all the tiles face down and mix them. Each player takes 7 (with 3 or 4 players, take 5).",
                "2. The player with the highest double puts it down first.",
                "3. Take turns adding a tile to either open end of the line: the touching ends must match.",
                "4. Can't go? Take one from the spare pile (or pass when it's empty).",
                "5. The first to use all their tiles wins the round."]
    elif game == "noughts":
        body = ["NOUGHTS AND CROSSES (2 players)", "",
                f"1. One player has the five {kit.piece_a}s, the other the five {kit.piece_b}s.",
                "2. Take turns putting one piece on an empty square of the lid.",
                "3. Three in a row (across, down or corner to corner) wins.",
                "4. All nine squares full and no row? It's a draw: play again."]
    else:
        body = ["MEMORY PAIRS (2 or more players)", "",
                "1. Mix the tiles and lay them all face down in rows.",
                "2. On your turn, turn over two tiles. If the pictures match, keep them and go again.",
                "3. If not, turn them back over in the same place: the next player goes.",
                "4. When all the pairs are found, the player with the most pairs wins."]
    return "\n".join([f"{look['set_name']} - {look['name']}", ""] + body + ["", "Put everything back in the box so nothing gets lost.", ""])


def _style_options():
    return {st["id"]: st["name"] for st in styles()}


def _pool_options(first="As the look has it"):
    return {"style": first, **{k: k.replace("_", " ").capitalize() for k in POOL}}


TEMPLATES = {
    "game_set": {
        "title": "Games in a gift box", "group": GROUP, "outputs": ["3d"], "build": gameset, "needs_folder": True,
        "picture_style": chatgpt.STYLES["game_piece"],
        "about": "A classic game in a themed costume, with a box that fits it exactly and a label in the lid: dominoes with "
                 "chocolate-chip or paw-print pips, noughts and crosses where the lid is the board, or memory pairs.",
        "fields": [
            CHOICE("game", "Game", "dominoes", {"dominoes": "Dominoes", "noughts": "Noughts and crosses (the lid is the board)",
                                                "memory": "Memory pairs"}),
            CHOICE("style", "Look", styles()[0]["id"], _style_options()),
            CHOICE("size", "Size", "standard", {key: v[1] for key, v in SIZES.items()}),
            when(CHOICE("dom_set", "Set", "double_six", {"double_six": "Double six (28 tiles)", "double_three": "Double three (10 tiles, for little ones)"}),
                 game=["dominoes"]),
            when(CHOICE("pairs", "Pairs", "8", {"6": "6 pairs (12 tiles)", "8": "8 pairs (16 tiles)", "12": "12 pairs (24 tiles)"}),
                 game=["memory"]),
            when(F("label", "Words on the lid (empty: the look's name and the game)", "lines", ""), game=["dominoes", "memory"]),
            FONT("Fredoka Bold"),
            when(CHOICE("pip_shape", "Pips", "style", {"style": "As the look has it", "chip": "Chocolate chips", "seed": "Seeds",
                                                        "spot": "Spots", "paw": "Paw prints", "star": "Stars", "shell": "Shells",
                                                        "sprinkle": "Sprinkles", "flower": "Flowers", "heart": "Hearts"}), game=["dominoes"]),
            CHOICE("tile_shape", "Tile shape", "style", {"style": "As the look has it", "rounded": "Rounded", "biscuit": "Biscuit (a bit wobbly)",
                                                         "scalloped": "Scalloped edge", "pebble": "Pebble", "plank": "Plank"}),
            CHOICE("texture", "Tile top", "style", {"style": "As the look has it", "crumbs": "Crumbs", "smooth": "Smooth",
                                                    "wood_grain": "Wood grain", "sand_ripples": "Sand ripples", "dots": "Dots",
                                                    "quilted": "Quilted", "scales": "Scales"}),
            when(CHOICE("divider", "Line across the middle", "style", {"style": "As the look has it", "groove": "A groove",
                                                                       "dotted": "Dots", "wavy": "Wavy line", "vine": "Little vine"}),
                 game=["dominoes"]),
            when(CHOICE("pieces_from", "Pieces made from", "shapes", {"shapes": "Articulator's own shapes",
                                                                     "models": "Your models (ChatGPT draws them, Tripo or Meshy makes them)"}),
                 game=["noughts"]),
            when(F("picture", "A picture of a piece (ChatGPT draws it; Tripo or Meshy makes the model)", "picture", "sample:bear",
                   subject="a chunky little elephant"), game=["noughts"], pieces_from=["models"]),
            when(F("model_a", "One side's piece (your model)", "model", "sample:pup"), game=["noughts"], pieces_from=["models"]),
            when(F("model_b", "The other side's piece (your model)", "model", "sample:piggy"), game=["noughts"], pieces_from=["models"]),
            when(CHOICE("piece_a", "Pieces: one side", "style", _pool_options()), game=["noughts"]),
            when(CHOICE("piece_b", "Pieces: the other side", "style", _pool_options()), game=["noughts"]),
            CHOICE("box_plan", "Box shape", "style", {"style": "As the look has it", "rounded": "Rounded", "tin": "Biscuit tin (clipped corners)",
                                                       "crate": "Travel crate", "rock": "Faceted rock pot", "planter": "Planter"}),
            CHOICE("box_style", "Box walls", "style", {"style": "As the look has it", "plain": "Plain", "planks": "Planks",
                                                       "stripes": "Stripes", "dots": "Dots", "scallops": "Scallops"}),
            CHOICE("lid_motif", "Little picture on the lid", "style", _pool_options()),
            SLOT("tile_slot", "Tiles and pieces", 1), SLOT("pip_slot", "Pips, pictures, other side's pieces", 2),
            SLOT("accent_slot", "Accent (the line, the board, the label)", 3), SLOT("box_slot", "Box and lid", 4),
            SLOT("words_slot", "Words on the label", 5),
        ]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
