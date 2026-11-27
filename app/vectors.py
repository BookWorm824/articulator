"""Flat outline tools for the relief and vector studio (stage C2).

  tidy        make an outline bigger or smaller, round its corners or cut them off at 45 degrees
  combine     join, cut away or keep the overlap with another outline
  copies      where the copies go: a grid, a ring round a centre, or spaced evenly along another outline (beads, petals)
  follow      words that bend: up or down an arch, or along the edge of another outline
  single line letters as one line each (the middle of each stroke), for scoring on a laser or thin even grooves
  drawn       an outline you draw point by point, with straight lines or a smooth curve through the points

Everything is in millimetres, worked on the cutting engine's exact flat shapes (manifold3d CrossSection).
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

CS = manifold3d.CrossSection
ROUND, SQUARE = manifold3d.JoinType.Round, manifold3d.JoinType.Square
MOST_COPIES = 200
MOST_POINTS = 300


# ----------------------------------------------------------------------------
# Tidy and combine
# ----------------------------------------------------------------------------
def tidy(cs, grow=0.0, corners=0.0, style="round"):
    """Grow (or shrink, negative) the outline by `grow` mm, then round (or cut off) every corner by `corners` mm."""
    if cs.is_empty():
        return cs
    join = SQUARE if style == "cut" else ROUND
    if grow:
        cs = cs.offset(grow, join, 2.0, 48)
    if corners > 0:
        r = float(corners)
        cs = cs.offset(-r, join, 2.0, 48).offset(r, join, 2.0, 48)          # outside corners
        cs = cs.offset(r, join, 2.0, 48).offset(-r, join, 2.0, 48)          # inside corners
    return cs


def combine(cs, other, how):
    if other is None or other.is_empty() or how not in ("join", "cut", "overlap"):
        return cs
    return cs + other if how == "join" else cs - other if how == "cut" else cs ^ other


# ----------------------------------------------------------------------------
# Paths: the outside edge of an outline, walked by distance
# ----------------------------------------------------------------------------
def outer_ring(cs):
    """The outside edge of an outline, anticlockwise, as points. An outline in several pieces (the letters of a word) is
    first drawn round as one, so a path follows all of it, not just its biggest piece."""
    import manifold3d
    if len(_outsides(cs)) > 1:
        b = cs.bounds()
        span = max(b[2] - b[0], b[3] - b[1])
        d = 0.5
        while d <= 0.25 * span:                       # grow until the pieces join, then shrink back by the same amount
            joined = cs.offset(d, manifold3d.JoinType.Round, 2.0, 32).offset(-d, manifold3d.JoinType.Round, 2.0, 32)
            if len(_outsides(joined)) == 1:
                cs = joined
                break
            d *= 1.6
    return _biggest_ring(cs)


def _outsides(cs):
    out = []
    for ring in cs.to_polygons():
        r = np.asarray(ring, dtype=float)
        if 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])) > 1e-6:
            out.append(r)
    return out


def _biggest_ring(cs):
    best, area = None, 0.0
    for ring in cs.to_polygons():
        r = np.asarray(ring, dtype=float)
        a = 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
        if a > area:
            best, area = r, a
    return best


def walk(ring):
    """(points closed, distance along at each point, total length)."""
    pts = np.vstack([ring, ring[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return pts, np.concatenate([[0.0], np.cumsum(seg)]), float(seg.sum())


def at_distance(pts, dist, total, s):
    """The point and the direction of travel at distance s along a closed path."""
    s = s % total
    i = int(np.clip(np.searchsorted(dist, s, side="right") - 1, 0, len(pts) - 2))
    t = (s - dist[i]) / max(dist[i + 1] - dist[i], 1e-12)
    p = pts[i] + (pts[i + 1] - pts[i]) * t
    d = pts[i + 1] - pts[i]
    return p, d / max(np.linalg.norm(d), 1e-12)


# ----------------------------------------------------------------------------
# Copies
# ----------------------------------------------------------------------------
def placements(kind, n=3, m=2, step=30.0, step2=30.0, radius=30.0, centre=(0.0, 0.0), path=None, turn=True):
    """Where each copy goes, as (move x, move y, turn degrees round the copy's own middle). The first is the original."""
    n = max(1, min(MOST_COPIES, int(n)))
    if kind == "grid":
        m = max(1, min(MOST_COPIES // n, int(m)))
        x0, y0 = -(n - 1) * step / 2, -(m - 1) * step2 / 2
        return [(x0 + i * step, y0 + j * step2, 0.0) for j in range(m) for i in range(n)]
    if kind == "ring":
        out = []
        for k in range(n):
            a = 2 * math.pi * k / n
            out.append((radius * math.sin(a), radius * math.cos(a), -math.degrees(a) if turn else 0.0))
        return out                                  # (round the layer's own place, the first one straight above it)
    if kind == "path" and path is not None:
        pts, dist, total = walk(path)
        out = []
        for k in range(n):
            p, d = at_distance(pts, dist, total, total * k / n)
            out.append((float(p[0]), float(p[1]), math.degrees(math.atan2(d[1], d[0])) if turn else 0.0))
        return out                                  # (absolute places on the path)
    return [(0.0, 0.0, 0.0)]


def copied(cs, kind, places, mid):
    """The outline repeated at the places (ring and grid moves are relative to the original; path places are absolute)."""
    parts = []
    for dx, dy, rot in places:
        c = cs.translate((-mid[0], -mid[1])).rotate(rot)
        c = c.translate((dx, dy)) if kind == "path" else c.translate((mid[0] + dx, mid[1] + dy))
        parts.append(c)
    return parts


# ----------------------------------------------------------------------------
# Words that follow a curve
# ----------------------------------------------------------------------------
def arched(glyphs, radius):
    """Letters bent round an arch of the given radius (mm): positive arches up (a rainbow), negative down (a smile)."""
    if not glyphs or abs(radius) < 1:
        return glyphs
    out = []
    for g in glyphs:
        b = g.bounds()
        cx = (b[0] + b[2]) / 2
        th = cx / radius
        moved = g.translate((-cx, 0.0)).rotate(-math.degrees(th))
        out.append(moved.translate((radius * math.sin(th), radius * math.cos(th) - radius)))
    return out


def along_edge(glyphs, outline, gap=1.0, inside=True):
    """Letters following an outline's edge, reading left to right across its top: just inside it (`gap` mm in from the edge,
    their tops towards it, like the words round a coin), or standing on the outside of it. The letters sit on a line drawn
    that far in (or out), so they keep their spacing."""
    if not glyphs or outline is None or outline.is_empty():
        return glyphs
    bs = [g.bounds() for g in glyphs]
    lo, hi = min(b[0] for b in bs), max(b[2] for b in bs)
    base = min(b[1] for b in bs)
    tall = max(b[3] for b in bs) - base
    line = outline.offset(-(gap + tall) if inside else gap, ROUND, 2.0, 64)
    ring = outer_ring(line) if not line.is_empty() else None
    if ring is None:
        return glyphs
    pts, dist, total = walk(np.asarray(ring)[::-1])                       # clockwise: left to right across the top
    top = int(np.argmax(pts[:-1, 1]))
    start = dist[top]
    mid = (lo + hi) / 2
    out = []
    for g, b in zip(glyphs, bs):
        cx = (b[0] + b[2]) / 2
        p, d = at_distance(pts, dist, total, start + (cx - mid))
        ang = math.degrees(math.atan2(d[1], d[0]))
        c = g.translate((-cx, -base)).rotate(ang)
        out.append(c.translate((float(p[0]), float(p[1]))))
    return out


# ----------------------------------------------------------------------------
# Single-line letters
# ----------------------------------------------------------------------------
def single_line_paths(cs, per_mm=12):
    """The middle line of every stroke of an outline (letters), as open paths of points in mm."""
    from PIL import Image, ImageDraw
    from skimage.morphology import skeletonize
    if cs.is_empty():
        return []
    b = cs.bounds()
    pad = 3
    w, h = int((b[2] - b[0]) * per_mm) + 2 * pad, int((b[3] - b[1]) * per_mm) + 2 * pad
    im = Image.new("L", (max(w, 4), max(h, 4)), 0)
    d = ImageDraw.Draw(im)
    to_px = lambda x, y: ((x - b[0]) * per_mm + pad, (b[3] - y) * per_mm + pad)       # noqa: E731
    rings = cs.to_polygons()
    for ring in rings:                              # outsides filled, holes cleared (rings are drawn biggest first)
        r = np.asarray(ring)
        a = 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
        if a > 0:
            d.polygon([to_px(x, y) for x, y in r], fill=255)
    for ring in rings:
        r = np.asarray(ring)
        a = 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
        if a < 0:
            d.polygon([to_px(x, y) for x, y in r], fill=0)
    sk = skeletonize(np.asarray(im) > 127)
    paths, deg = _trace(sk)
    spur = 0.12 * max(b[3] - b[1], 1.0) * per_mm                       # little dead-end twigs at the joins are left out
    paths = [q for q in paths if not ((deg[q[0]] == 1 or deg[q[-1]] == 1) and (deg[q[0]] > 2 or deg[q[-1]] > 2) and len(q) < spur)]
    out = []
    from skimage.measure import approximate_polygon
    for p in paths:
        if len(p) < 2:
            continue
        p = approximate_polygon(np.asarray(p, dtype=float), 0.6)
        out.append([((c - pad) / per_mm + b[0], b[3] - (r - pad) / per_mm) for r, c in p])
    return [q for q in out if _length(q) > 0.6]


def _length(q):
    q = np.asarray(q)
    return float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1))) if len(q) > 1 else 0.0


def _trace(sk):
    """Walk a one-pixel-wide skeleton into paths, breaking at ends and junctions."""
    ys, xs = np.nonzero(sk)
    on = set(zip(ys.tolist(), xs.tolist()))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    deg = {p: sum((p[0] + a, p[1] + b) in on for a, b in nb) for p in on}
    used = set()
    paths = []

    def edge(a, b):
        return (a, b) if a < b else (b, a)

    starts = [p for p in on if deg[p] != 2] + list(on)
    for s in starts:
        for a, b in nb:
            q = (s[0] + a, s[1] + b)
            if q not in on or edge(s, q) in used:
                continue
            path = [s, q]
            used.add(edge(s, q))
            prev, cur = s, q
            while deg[cur] == 2:
                nxt = next(((cur[0] + a2, cur[1] + b2) for a2, b2 in nb if (cur[0] + a2, cur[1] + b2) in on
                            and (cur[0] + a2, cur[1] + b2) != prev and edge(cur, (cur[0] + a2, cur[1] + b2)) not in used), None)
                if nxt is None:
                    break
                used.add(edge(cur, nxt))
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)
    return paths, deg


def stroked(paths, pen):
    """Paths drawn with a round pen `pen` mm wide, as one outline."""
    r = pen / 2
    polys = []
    for q in paths:
        q = np.asarray(q, dtype=float)
        for a, b in zip(q[:-1], q[1:]):
            d = b - a
            L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            n = np.array([-d[1], d[0]]) / L * r
            polys.append([tuple(a - n), tuple(b - n), tuple(b + n), tuple(a + n)])
        for p in q:
            polys.append([(p[0] + r * math.cos(t), p[1] + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)])
    return CS(polys, manifold3d.FillRule.Positive) if polys else CS()


# ----------------------------------------------------------------------------
# Drawn outlines
# ----------------------------------------------------------------------------
def read_points(value):
    import json
    try:
        pts = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return []
    if not isinstance(pts, list):
        return []
    out = []
    for q in pts[:MOST_POINTS]:
        try:
            x, y = float(q[0]), float(q[1])
        except (TypeError, ValueError, IndexError):
            continue
        if abs(x) <= 1000 and abs(y) <= 1000:
            out.append((x, y))
    return out


def smooth_closed(pts, per=10):
    """A smooth closed curve through the points (Catmull-Rom)."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        for t in np.linspace(0, 1, per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return out


def crossings(pts):
    """Places where a closed outline crosses itself."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    hits = []
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = p[j], p[(j + 1) % n]
            den = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
            if abs(den) < 1e-12:
                continue
            t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / den
            u = ((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])) / den
            if 0 < t < 1 and 0 < u < 1:
                hits.append((float(a[0] + t * (b[0] - a[0])), float(a[1] + t * (b[1] - a[1]))))
    return hits


def drawn(pts, smooth=False):
    """A drawn outline as a flat shape (its loops filled however it was drawn round)."""
    if len(pts) < 3:
        return CS()
    ring = smooth_closed(pts) if smooth else pts
    return CS([[(float(x), float(y)) for x, y in ring]], manifold3d.FillRule.NonZero)
