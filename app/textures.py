"""Texture studio: patterns on the outside of a pot, cup, can sleeve or flat tile (the plan: articulator-plan-makers.md, Batch 9).

The pattern is worked out point by point on a fine grid and pushed out from the surface by the depth you choose, so it
prints as real bumps and grooves, not a picture. Patterns repeat a whole number of times round, so there's no seam.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHOICE, MM, SLOT, F, Made, when

GROUP = "Workshop"
M = manifold3d.Manifold

PATTERNS = {"knurl": "Diamonds (knurled)", "honeycomb": "Honeycomb", "ribs": "Ribs", "spiral": "Spiral ribs", "waves": "Waves",
            "bricks": "Bricks", "dots": "Dots", "scales": "Scales", "weave": "Basket weave"}
OBJECTS = {"pot": "Plant pot (with a drainage hole)", "cup": "Cup, vase or pencil pot", "sleeve": "Sleeve for a can or glass",
           "tile": "Flat tile or coaster"}
SHAPES = {"round": "Round", "hexagon": "Hexagon", "square": "Rounded square"}
PROFILES = {"straight": "Straight", "tapered": "Narrower at the bottom", "bulge": "Bulging (vase)"}
MOST_POINTS = 360_000


# ----------------------------------------------------------------------------
# The patterns: each gives a height from 0 to 1 at (x, y), measured in pattern cells (one cell = the pattern size)
# ----------------------------------------------------------------------------
def _tri(t):
    return 1 - 2 * np.abs(t - np.floor(t) - 0.5)


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def pattern(kind, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if kind == "ribs":
        return 0.5 + 0.5 * np.cos(2 * np.pi * x)
    if kind == "spiral":
        return 0.5 + 0.5 * np.cos(2 * np.pi * (x + 0.5 * y))
    if kind == "waves":
        return 0.5 + 0.5 * np.cos(2 * np.pi * (y + 0.18 * np.sin(2 * np.pi * x)))
    if kind == "knurl":
        return np.minimum(_tri(x + y), _tri(x - y))
    if kind == "honeycomb":
        row = math.sqrt(3) / 2
        best = np.full(x.shape, 9.0)
        for ox, oy in ((0.0, 0.0), (0.5, row)):
            cx = np.round(x - ox) + ox
            cy = np.round((y - oy) / (2 * row)) * 2 * row + oy
            dx, dy = np.abs(x - cx), np.abs(y - cy)
            best = np.minimum(best, np.maximum(dx, 0.5 * dx + row * dy))
        return _smooth((0.5 - best) / 0.12)
    if kind == "bricks":
        r = np.floor(y / 0.5)
        fy = y / 0.5 - r
        fx = x + 0.5 * (r % 2)
        fx = fx - np.floor(fx)
        d = np.minimum(np.minimum(fy, 1 - fy) * 0.5, np.minimum(fx, 1 - fx))
        return _smooth(d / 0.07)
    if kind == "dots":
        best = np.full(x.shape, 9.0)
        for ox, oy in ((0.0, 0.0), (0.5, 0.5)):
            dx = x - ox - np.round(x - ox)
            dy = y - oy - np.round(y - oy)
            best = np.minimum(best, np.hypot(dx, dy))
        return np.sqrt(np.clip(1 - (best / 0.3) ** 2, 0, 1))
    if kind == "scales":
        out = np.zeros(x.shape)
        done = np.zeros(x.shape, bool)
        base = np.floor(y / 0.5)
        for k in (0, 1, 2):
            row = base + k
            cy = row * 0.5
            shift = 0.5 * (row % 2)
            cx = np.round(x - shift) + shift
            d = np.hypot(x - cx, y - cy)
            inside = (d < 0.5) & (y <= cy) & ~done
            out = np.where(inside, 0.25 + 0.75 * (d / 0.5) ** 2, out)
            done |= inside
        return out
    if kind == "weave":
        ix, iy = np.floor(2 * x), np.floor(2 * y)
        fx, fy = 2 * x - ix, 2 * y - iy
        across = ((ix + iy) % 2) == 0
        a = np.sin(np.pi * fy) ** 0.5 * (0.65 + 0.35 * np.sin(np.pi * fx))
        b = np.sin(np.pi * fx) ** 0.5 * (0.65 + 0.35 * np.sin(np.pi * fy))
        return np.where(across, a, b)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Building a round thing with a patterned outside
# ----------------------------------------------------------------------------
def section_radius(shape, theta, d):
    """How far the outline of a pot of width d is from its middle, at each angle."""
    if shape == "hexagon":
        a = (d / 2) * math.cos(math.pi / 6)
        t = np.mod(theta, math.pi / 3) - math.pi / 6
        return a / np.cos(t)
    if shape == "square":
        n = 4.0
        return (d / 2) / (np.abs(np.cos(theta)) ** n + np.abs(np.sin(theta)) ** n) ** (1 / n)
    return np.full(np.shape(theta), d / 2)


def profile_scale(profile, z, H, bottom):
    """How wide the pot is at height z, as a share of its top width."""
    t = np.clip(z / H, 0, 1)
    if profile == "tapered":
        return bottom + (1 - bottom) * t
    if profile == "bulge":
        return bottom + (1 - bottom) * t + 0.22 * np.sin(np.pi * t) ** 1.5
    return np.ones_like(t)


def walled(shape, d, profile, bottom, z0, z1, n_u, n_v, push=None, H=None, printable=False):
    """A closed solid from z0 to z1: its outline at each height, pushed out by `push` (an n_v x n_u array of mm), if any.
    printable: no part of the outside leans out further than 45 degrees going up (the underside of every bump is
    chamfered), so it prints without supports."""
    H = H or (z1 - z0)
    theta = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    z = np.linspace(z0, z1, n_v)
    r = section_radius(shape, theta, d)[None, :] * profile_scale(profile, np.clip(z, 0, H), H, bottom)[:, None]
    if push is not None:
        r = r + push
    if printable:
        rise = (z[1] - z[0]) * 0.95
        for j in range(1, n_v):
            r[j] = np.minimum(r[j], r[j - 1] + rise)
    xs, ys = r * np.cos(theta)[None, :], r * np.sin(theta)[None, :]
    zs = np.repeat(z[:, None], n_u, axis=1)
    side = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3)
    verts = np.vstack([side, [[0, 0, z0], [0, 0, z1]]]).astype(np.float32)
    B, T = n_u * n_v, n_u * n_v + 1
    i = np.arange(n_u)
    j = np.arange(n_v - 1)
    a = (j[:, None] * n_u + i[None, :]).ravel()
    b = (j[:, None] * n_u + ((i + 1) % n_u)[None, :]).ravel()
    c = b + n_u
    dd = a + n_u
    tris = [np.stack([a, b, c], 1), np.stack([a, c, dd], 1),
            np.stack([np.full(n_u, B), (i + 1) % n_u, i], 1),
            np.stack([np.full(n_u, T), (n_v - 1) * n_u + i, (n_v - 1) * n_u + (i + 1) % n_u], 1)]
    mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=np.vstack(tris).astype(np.uint32))
    return M(mesh)


def fade(z, lo, hi, soft=1.2):
    """1 in the patterned band between lo and hi, easing down to 0 over `soft` mm at each end."""
    return _smooth((z - lo) / soft) * _smooth((hi - z) / soft)


def grid_size(length_round, H, step, most=MOST_POINTS):
    n_u = max(48, int(math.ceil(length_round / step)))
    n_v = max(8, int(math.ceil(H / step)) + 1)
    while n_u * n_v > most:
        n_u, n_v = int(n_u * 0.9), max(8, int(n_v * 0.9))
    return n_u, n_v


def textured_round(s, notes):
    shape, prof = s["shape"], s["profile"]
    H, size, depth, wall = s["height"], s["size"], s["depth"], s["wall"]
    if s["object"] == "sleeve":
        d_in = s["can_d"] + 2 * (makers_fit() + 0.4)
        shape, prof = "round", "straight"
        d = d_in + 2 * wall
    else:
        d = s["width"]
    bottom = s["bottom_pct"] / 100
    round_len = float(np.mean(section_radius(shape, np.linspace(0, 2 * np.pi, 720, endpoint=False), d))) * 2 * math.pi
    mid = float(profile_scale(prof, np.array([H / 2]), H, bottom)[0])
    reps = max(3, int(round(round_len * mid / size)))
    step = max(0.3, min(0.7, size / 12))
    n_u, n_v = grid_size(round_len, H, step)
    n_u = max(n_u - n_u % reps, reps * 8)                     # every repeat gets the same number of points: no seam
    z = np.linspace(0, H, n_v)
    u = np.arange(n_u) / n_u * reps
    cell_h = round_len * mid / reps                           # cells about as tall as they are wide, halfway up
    x, y = np.meshgrid(u, z / cell_h)
    lo = s["floor"] + 1.0 if s["object"] != "sleeve" else 1.5
    hi = H - s["plain_top"]
    push = depth * pattern(s["pattern"], x, y) * fade(z, lo, hi)[:, None]
    outer = walled(shape, d, prof, bottom, 0.0, H, n_u, n_v, push, H, printable=True)
    n_in = max(96, n_u // 3)
    if s["object"] == "sleeve":
        inner = M.cylinder(H + 2, d_in / 2, d_in / 2, 256).translate((0, 0, -1))
        notes.append(f"Fits a can or glass {s['can_d']:g} mm across, with a {(d_in - s['can_d']) / 2:.2f} mm gap all round.")
    else:
        rows = max(16, n_v // 4)
        inner = walled(shape, d, prof, bottom, s["floor"], H + 2, n_in, rows, np.full((rows, n_in), -wall), H)
    thing = outer - inner
    if s["object"] == "pot":
        dh = min(12.0, d * bottom * 0.15)
        thing = thing - M.cylinder(s["floor"] + 2, dh / 2, dh / 2, 48).translate((0, 0, -1))
        notes.append("The drainage hole lets water out; stand it on a saucer.")
    notes.append(f"The pattern repeats {reps} times round, {depth:g} mm deep, with a plain band {s['plain_top']:g} mm deep at the top.")
    return thing


def textured_tile(s, notes):
    W, D, t, size, depth, border = s["tile_w"], s["tile_d"], s["tile_t"], s["size"], s["depth"], s["plain_top"]
    step = max(0.3, min(0.6, size / 12))
    n_x = max(16, int(math.ceil(W / step)) + 1)
    n_y = max(16, int(math.ceil(D / step)) + 1)
    while n_x * n_y > MOST_POINTS:
        n_x, n_y = int(n_x * 0.9), int(n_y * 0.9)
    xs, ys = np.linspace(-W / 2, W / 2, n_x), np.linspace(-D / 2, D / 2, n_y)
    X, Y = np.meshgrid(xs, ys)
    edge = np.minimum(W / 2 - np.abs(X), D / 2 - np.abs(Y))
    h = depth * pattern(s["pattern"], X / size, Y / size) * _smooth((edge - border) / 1.2)
    top = np.stack([X, Y, t + h], -1).reshape(-1, 3)
    bot = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
    n = n_x * n_y
    verts = np.vstack([top, bot]).astype(np.float32)
    i, j = np.meshgrid(np.arange(n_x - 1), np.arange(n_y - 1))
    a = (j * n_x + i).ravel()
    b, c, d = a + 1, a + 1 + n_x, a + n_x
    tris = [np.stack([a, b, c], 1), np.stack([a, c, d], 1), np.stack([a + n, c + n, b + n], 1), np.stack([a + n, d + n, c + n], 1)]
    ring = ([k for k in range(n_x)] + [k * n_x + n_x - 1 for k in range(1, n_y)] +
            [(n_y - 1) * n_x + k for k in range(n_x - 2, -1, -1)] + [k * n_x for k in range(n_y - 2, 0, -1)])
    ring = np.array(ring)
    nxt = np.roll(ring, -1)
    tris += [np.stack([ring, ring + n, nxt + n], 1), np.stack([ring, nxt + n, nxt], 1)]
    tile = M(manifold3d.Mesh(vert_properties=verts, tri_verts=np.vstack(tris).astype(np.uint32)))
    if tile.volume() < 0:
        raise RuntimeError("tile came out inside out")
    notes.append(f"A {W:g} x {D:g} mm tile, {t:g} mm thick, with the pattern standing {depth:g} mm proud and a plain border of {border:g} mm.")
    return tile


def makers_fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


def texture_studio(s, output):
    made = Made()
    if s["object"] == "tile":
        thing = textured_tile(s, made.notes)
    else:
        thing = textured_round(s, made.notes)
    if thing.is_empty() or thing.status() != manifold3d.Error.NoError:
        made.warnings.append("That pattern didn't come out as a solid piece. Try a bigger pattern size or less depth.")
        return made
    made.add(s["slot"], thing, s["object"])
    if s["depth"] > s["size"] * 0.3:
        made.notes.append("The pattern is deep for its size, so the underside of each bump is sloped (no steeper than 45 degrees) to "
                          "print without supports. It looks a little softer underneath than on top.")
    made.notes.append("It prints as it is, the right way up, with no supports: the underside of every bump slopes at 45 degrees or less.")
    return made


_ROUND_ONLY = {"object": ["pot", "cup", "sleeve"]}
TEMPLATES = {
    "texture_studio": {
        "title": "Texture studio", "group": GROUP, "outputs": ["3d"], "build": texture_studio,
        "about": "A plant pot, cup, can sleeve or flat tile with a real pattern on the outside: diamonds, honeycomb, ribs, waves, bricks, dots, scales or basket weave.",
        "fields": [CHOICE("object", "Make", "pot", OBJECTS), CHOICE("pattern", "Pattern", "honeycomb", PATTERNS),
                   MM("size", "Pattern size", 10, 3, 40, step=0.5), MM("depth", "How far it stands out", 1.2, 0.3, 4, step=0.1),
                   when(CHOICE("shape", "Shape", "round", SHAPES), object=["pot", "cup"]),
                   when(CHOICE("profile", "Side shape", "tapered", PROFILES), object=["pot", "cup"]),
                   when(MM("width", "Width at the top", 90, 30, 220), object=["pot", "cup"]),
                   when(MM("can_d", "Can or glass width", 66, 30, 120, step=0.5), object=["sleeve"]),
                   when(MM("height", "Height", 85, 15, 220), **_ROUND_ONLY),
                   when(F("bottom_pct", "Bottom width (% of the top)", "number", 80, min=50, max=100, step=5), object=["pot", "cup"]),
                   when(MM("wall", "Wall thickness", 2.0, 1.2, 5, step=0.1), **_ROUND_ONLY),
                   when(MM("floor", "Floor thickness", 2.4, 1.2, 8, step=0.2), object=["pot", "cup"]),
                   when(MM("tile_w", "Tile width", 100, 20, 240), object=["tile"]),
                   when(MM("tile_d", "Tile depth", 100, 20, 240), object=["tile"]),
                   when(MM("tile_t", "Tile thickness", 3, 1.2, 12, step=0.2), object=["tile"]),
                   MM("plain_top", "Plain band at the top (or round a tile)", 4, 0, 30),
                   SLOT("slot", "Filament", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        makers.GROUPS.append(GROUP)


_join_library()
