"""More relief layers (relief and vector studio, stage C3).

  sweep     a moulding swept along the edge of another layer (a rope border, a row of beads, a rounded rim), or across the
            band between the edges of two layers (a picture frame with an ogee, cove or stepped profile)
  texture   a pattern tiled over another layer's area: fish scales, bricks, basket weave, dots, waves, honeycomb
  model     a 3D model pressed flat into a low relief (a figure on a coin or plaque), seen from the front, side or top;
            the lowest part can be flattened away so only the figure stands up

Each one gives its layer an outline and its own heights; the relief then raises, carves or blends it like any layer.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from scipy import ndimage

CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
SWEEPS = {"round": "Half round", "rope": "Twisted rope", "beads": "A row of beads", "v": "V ridge", "cove": "Cove (curves in)",
          "ogee": "Ogee (S curve, like a picture frame)", "step": "Steps"}
TEXTURES = {"scales": "Fish or dragon scales", "brick": "Bricks", "weave": "Basket weave", "dots": "Dots", "waves": "Waves",
            "hex": "Honeycomb"}
VIEWS = {"front": "From the front", "side": "From the side", "top": "From above"}


# ----------------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------------
def _ring_points(cs, step=0.25):
    from . import vectors
    ring = vectors.outer_ring(cs)
    if ring is None:
        return None, None
    pts, dist, total = vectors.walk(ring)
    n = max(16, int(total / step))
    s = np.linspace(0, total, n, endpoint=False)
    out = np.array([vectors.at_distance(pts, dist, total, x)[0] for x in s])
    return out, s


def across(kind, u):
    """A profile across a band: u from 0 (one side) to 1 (the other), height 0..1."""
    u = np.clip(u, 0, 1)
    c = 2 * u - 1
    if kind == "v":
        return 1 - np.abs(c)
    if kind == "cove":
        return 1 - np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1))
    if kind == "ogee":
        return np.clip(0.55 * (0.5 - 0.5 * np.cos(np.pi * u)) + 0.45 * np.sqrt(np.clip(1 - c * c, 0, 1)) * (u > 0.45), 0, 1)
    if kind == "step":
        return 0.35 + 0.65 * np.clip(np.floor(u * 3) / 2, 0, 1) * (u < 0.999)
    return np.sqrt(np.clip(1 - c * c, 0, 1))                           # round (and rope and beads, before their pattern)


def sweep(edge1, width, kind, height, edge2=None):
    """(outline, heights(X, Y)) of a moulding along edge1 (width mm wide, centred on it), or across the band from edge1
    to edge2."""
    from scipy.spatial import cKDTree
    p1, s1 = _ring_points(edge1)
    if p1 is None:
        return CS(), None
    t1 = cKDTree(p1)
    if edge2 is not None and not edge2.is_empty():
        band = (edge1 - edge2) if edge1.area() >= edge2.area() else (edge2 - edge1)
        p2, _ = _ring_points(edge2)
        t2 = cKDTree(p2)

        def heights(X, Y):
            q = np.column_stack([X.ravel(), Y.ravel()])
            d1, i1 = t1.query(q)
            d2, _ = t2.query(q)
            u = d1 / np.maximum(d1 + d2, 1e-9)
            h = across(kind, u)
            if kind in ("rope", "beads"):
                h = _pattern(kind, h, s1[i1], u, max(1.0, float(np.median(d1 + d2))))
            return (h * height).reshape(X.shape)
        return band, heights
    w = float(width)
    band = edge1.offset(w / 2, ROUND, 2.0, 64) - edge1.offset(-w / 2, ROUND, 2.0, 64)

    def heights(X, Y):
        q = np.column_stack([X.ravel(), Y.ravel()])
        d, i = t1.query(q)
        u = 0.5 + 0.5 * np.clip(d / (w / 2), 0, 1) * np.sign(_side(edge1, q))
        h = across(kind if kind not in ("cove", "ogee", "step") else kind, u)
        if kind in ("rope", "beads"):
            h = _pattern(kind, h, s1[i], u, w)
        return (h * height).reshape(X.shape)
    return band, heights


def _side(cs, q):
    """+1 outside the outline, -1 inside (so a one-edge moulding knows which half it is on)."""
    from . import makers
    b = cs.bounds()
    pitch = max((b[2] - b[0]) / 600, 0.05)
    xs = np.arange(b[0] - 2, b[2] + 2, pitch)
    ys = np.arange(b[1] - 2, b[3] + 2, pitch)
    m = makers._raster(cs, xs, ys)
    ix = np.clip(((q[:, 0] - xs[0]) / pitch).astype(int), 0, len(xs) - 1)
    iy = np.clip(((q[:, 1] - ys[0]) / pitch).astype(int), 0, len(ys) - 1)
    return np.where(m[iy, ix], -1.0, 1.0)


def _pattern(kind, h, s, u, w):
    """Rope strands twisting round, or beads in a row, on top of a round profile."""
    if kind == "rope":
        pitch = 1.6 * w
        twist = np.abs(np.sin(np.pi * (s / pitch + u * 0.8)))
        return h * (0.72 + 0.28 * twist)
    r = w / 2
    ds = (np.mod(s, w) - w / 2)
    dd = (u - 0.5) * w
    return np.sqrt(np.clip(1 - (ds * ds + dd * dd) / (r * r), 0, 1))


# ----------------------------------------------------------------------------
# Textures
# ----------------------------------------------------------------------------
def texture(kind, X, Y, step):
    """A pattern of heights 0..1 repeating every `step` mm."""
    s = max(1.0, float(step))
    if kind == "brick":
        row = np.floor(Y / (s / 2))
        x = X + (row % 2) * s / 2
        fx, fy = np.mod(x, s), np.mod(Y, s / 2)
        edge = np.minimum.reduce([fx, s - fx, fy, s / 2 - fy])
        return np.clip((edge - 0.06 * s) / (0.08 * s), 0, 1)
    if kind == "weave":
        i, j = np.floor(X / s), np.floor(Y / s)
        fx, fy = np.mod(X, s) / s, np.mod(Y, s) / s
        flat = ((i + j) % 2 == 0)
        along = np.where(flat, fx, fy)
        cross = np.where(flat, fy, fx)
        return (0.55 + 0.45 * np.sin(np.pi * along)) * np.sqrt(np.clip(np.sin(np.pi * cross), 0, 1))
    if kind == "dots":
        row = np.floor(Y / (s * 0.866))
        x = X + (row % 2) * s / 2
        dx, dy = np.mod(x, s) - s / 2, np.mod(Y, s * 0.866) - s * 0.433
        r = s * 0.38
        return np.sqrt(np.clip(1 - (dx * dx + dy * dy) / (r * r), 0, 1))
    if kind == "waves":
        return 0.5 + 0.5 * np.sin(2 * np.pi * X / s + 1.2 * np.sin(2 * np.pi * Y / (2 * s)))
    if kind == "hex":
        # distance to the nearest hexagon centre, measured the hexagon's way: grooves between raised cells
        a = s / math.sqrt(3)
        q = (math.sqrt(3) / 3 * X - Y / 3) / a
        r = (2 / 3 * Y) / a
        x, z = q, r
        y = -x - z
        rx, ry, rz = np.round(x), np.round(y), np.round(z)
        dx, dy, dz = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
        fix_x = (dx > dy) & (dx > dz)
        fix_y = ~fix_x & (dy > dz)
        rx = np.where(fix_x, -ry - rz, rx)
        ry = np.where(fix_y, -rx - rz, ry)
        rz = np.where(~fix_x & ~fix_y, -rx - ry, rz)
        cx = a * math.sqrt(3) * (rx + rz / 2)
        cy = a * 1.5 * rz
        ux, uy = X - cx, Y - cy
        hexd = np.maximum.reduce([np.abs(uy), np.abs(uy * 0.5 + ux * 0.866), np.abs(-uy * 0.5 + ux * 0.866)])
        inner = s / 2
        return np.clip((inner - hexd) / (0.12 * s), 0, 1)
    # scales: rows of round scales, each row overlapping the one above (like a fish or a dragon)
    R = s * 0.62
    out = np.zeros_like(X, dtype=float)
    done = np.zeros_like(X, dtype=bool)
    base = np.floor(Y / (s * 0.5))
    for k in (0, 1, 2):                                              # lower rows lie on top
        row = base + k - 1
        cy = row * s * 0.5
        cx = np.round((X - (row % 2) * s / 2) / s) * s + (row % 2) * s / 2
        dd = np.hypot(X - cx, Y - cy)
        inside = (dd < R) & (Y >= cy - 0.02) & ~done
        val = 0.35 + 0.65 * np.clip((Y - cy) / R, 0, 1) * np.sqrt(np.clip(1 - (dd / R) ** 2, 0, 1)) ** 0.5
        out = np.where(inside, val, out)
        done |= inside
    return out


# ----------------------------------------------------------------------------
# A 3D model pressed flat
# ----------------------------------------------------------------------------
def depth_map(solid, view="front", px=420):
    """How near each spot of the model is to you, seen from the front, side or top: (heights 0..1, mask, mm per pixel,
    the picture's left and bottom in mm). Drawn back to front with every triangle's nearness as its colour."""
    from PIL import Image, ImageDraw
    from . import repair
    v, f = repair.from_manifold(solid)
    v = np.asarray(v, dtype=float)
    if view == "front":                                                 # looking along +y: x across, z up, near = -y
        P = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    elif view == "side":                                                # looking along -x: y across, z up, near = +x
        P = np.column_stack([v[:, 1], v[:, 2], v[:, 0]])
    else:                                                               # from above: x across, y up, near = +z
        P = np.column_stack([v[:, 0], v[:, 1], v[:, 2]])
    lo, hi = P.min(axis=0), P.max(axis=0)
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-6)
    k = (px - 4) / span
    W, H = int((hi[0] - lo[0]) * k) + 4, int((hi[1] - lo[1]) * k) + 4
    near = (P[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-6)
    tri = P[f]
    tn = near[f].mean(axis=1)
    order = np.argsort(tn)
    im = Image.new("RGB", (W, H), (0, 0, 0))
    mask = Image.new("L", (W, H), 0)
    d, dm = ImageDraw.Draw(im), ImageDraw.Draw(mask)
    for i in order:
        pts = [((x - lo[0]) * k + 2, H - ((y - lo[1]) * k + 2)) for x, y, _ in tri[i]]
        val = int(tn[i] * 16777215)
        col = ((val >> 16) & 255, (val >> 8) & 255, val & 255)
        d.polygon(pts, fill=col)
        dm.polygon(pts, fill=255)
    a = np.asarray(im).astype(np.int64)
    depth = ((a[:, :, 0] << 16) + (a[:, :, 1] << 8) + a[:, :, 2]) / 16777215.0
    m = np.asarray(mask) > 127
    return depth[::-1], m[::-1], 1 / k, (lo[0] - 2 / k, lo[1] - 2 / k)


def pressed(solid, view, width, height, flat_below=0.0, detail=1.0):
    """(outline, heights(X, Y)) of a model pressed into a low relief `width` mm across and `height` mm tall at its nearest.
    Big differences in depth are squeezed and small details kept (a simple bas-relief: smoothed shape plus boosted detail)."""
    from skimage import measure
    depth, mask, mm, (x0, y0) = depth_map(solid, view)
    if not mask.any():
        return CS(), None
    # squeeze the depth inside the figure to 0..1 and keep its fine detail
    d = np.where(mask, depth, 0.0)
    lo = d[mask].min()
    d = np.where(mask, (d - lo) / max(d[mask].max() - lo, 1e-6), 0.0)
    smooth = ndimage.gaussian_filter(d, 6)
    norm = ndimage.gaussian_filter(mask.astype(float), 6)
    base = np.where(norm > 1e-3, smooth / np.maximum(norm, 1e-3), 0)
    h = np.clip(0.55 * base ** 0.8 + (0.45 + 0.6 * (detail - 1)) * (d - base) * 2.2 + 0.45 * base, 0, None)
    h = ndimage.gaussian_filter(h, 0.8) * mask
    top = h.max()
    h = h / top if top > 0 else h
    if flat_below > 0:                                                   # the lowest part flattened away
        h = np.clip((h - flat_below) / max(1 - flat_below, 1e-6), 0, 1)
        mask = mask & (h > 0)
    # the outline: round the figure's edge
    polys = []
    for c in measure.find_contours(np.pad(mask, 1).astype(float), 0.5):
        c = measure.approximate_polygon(c, 0.7)
        if len(c) >= 3:
            polys.append([(float(x - 1), float(y - 1)) for y, x in c])
    if not polys:
        return CS(), None
    cs = CS(polys, manifold3d.FillRule.EvenOdd)
    b = cs.bounds()
    scale = float(width) / max(b[2] - b[0], 1e-6)                       # pixels -> mm, centred
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    outline = cs.translate((-cx, -cy)).scale((scale, scale))
    rows, cols = h.shape

    def heights(X, Y):
        pc = X / scale + cx
        pr = Y / scale + cy
        return ndimage.map_coordinates(h, [pr.ravel(), pc.ravel()], order=1, mode="constant").reshape(X.shape) * height
    del rows, cols, mm, x0, y0
    return outline, heights
