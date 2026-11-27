"""Articulator - your own drawings (.svg files from Inkscape, Illustrator, Cricut Design Space, Canva and the like).

A drawing is kept beside a picture of itself: <name>.svg and <name>.png in the project's pictures folder. Everything
that takes a picture can use the PNG; the picture tools that work in colour areas (charms, cookie cutters, layered
pictures) use the drawing's exact shapes instead, so edges come out crisp.

What it reads: filled shapes and lines (paths, circles, rectangles, polygons...) with their colours, in drawing order
(later shapes cover earlier ones). It ignores text that hasn't been turned into shapes, pictures inside the drawing,
gradients (they count as their first colour) and anything invisible. Nothing in the file is fetched from the internet.
"""
from __future__ import annotations

import io
import math
import re
from pathlib import Path

import manifold3d
import numpy as np
from PIL import Image, ImageDraw

CS = manifold3d.CrossSection
NONZERO, EVENODD = manifold3d.FillRule.NonZero, manifold3d.FillRule.EvenOdd


def looks_like_svg(name, data: bytes) -> bool:
    head = data[:2000].lstrip().lower()
    return str(name).lower().endswith(".svg") or head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in data[:5000].lower())


def _parse(data: bytes):
    from svgelements import SVG
    text = data.decode("utf-8", errors="replace")
    if "<!ENTITY" in text.upper():                    # no tricks: entity definitions can make a file blow up when read
        raise ValueError("I couldn't read that drawing. Try saving it again as a plain SVG.")
    try:
        return SVG.parse(io.StringIO(text), reify=True, ppi=96.0)
    except Exception:
        raise ValueError("I couldn't read that drawing. Try saving it again as a plain SVG.") from None


def _rgb(colour):
    """(r, g, b) for a colour that shows, or None for none / see-through."""
    if colour is None or getattr(colour, "value", None) is None:
        return None
    try:
        if colour.alpha is not None and colour.alpha < 20:
            return None
        return (int(colour.red), int(colour.green), int(colour.blue))
    except Exception:
        return None


def _points(sub, tol):
    """A subpath as a list of points, curves broken into short straight bits."""
    from svgelements import Close, Line, Move
    pts = []
    closed = False
    for seg in sub:
        if isinstance(seg, Move):
            if seg.end is not None:
                pts.append((seg.end.x, seg.end.y))
            continue
        if isinstance(seg, Close):
            closed = True
            continue
        if seg.start is None or seg.end is None:
            continue
        if isinstance(seg, Line):
            pts.append((seg.end.x, seg.end.y))
            continue
        try:
            length = seg.length(error=1e-3)
        except Exception:
            length = abs(complex(seg.end.x - seg.start.x, seg.end.y - seg.start.y))
        n = int(min(200, max(4, length / tol)))
        for t in np.linspace(0, 1, n + 1)[1:]:
            p = seg.point(float(t))
            pts.append((p.x, p.y))
    if len(pts) > 2 and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
        closed = True
    return [(x, -y) for x, y in pts], closed                   # SVG counts y downwards; flip it


def _capsules(pts, closed, half):
    """A line of the given half-width along the points, as one flat shape (round ends and corners)."""
    if half <= 0 or len(pts) < 2:
        return CS()
    ring = list(pts) + ([pts[0]] if closed else [])
    polys = []
    k = 10
    for (ax, ay), (bx, by) in zip(ring, ring[1:]):
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-9:
            continue
        a0 = math.atan2(dy, dx)
        poly = [(bx + half * math.cos(a0 - math.pi / 2 + math.pi * i / k), by + half * math.sin(a0 - math.pi / 2 + math.pi * i / k)) for i in range(k + 1)]
        poly += [(ax + half * math.cos(a0 + math.pi / 2 + math.pi * i / k), ay + half * math.sin(a0 + math.pi / 2 + math.pi * i / k)) for i in range(k + 1)]
        polys.append(poly)
    return CS(polys, NONZERO) if polys else CS()


def layers(data: bytes):
    """The drawing as colour areas that don't overlap: [((r, g, b), CrossSection)], in drawing units (y up)."""
    from svgelements import Path as SvgPath, Shape
    svg = _parse(data)
    shapes = [e for e in svg.elements() if isinstance(e, Shape)]
    if not shapes:
        raise ValueError("That drawing has no shapes I can use. If it has words, turn them into shapes (in Inkscape: Path > Object to Path).")
    # a sensible size for the little straight bits curves are broken into
    try:
        bb = svg.bbox()
        span = max(bb[2] - bb[0], bb[3] - bb[1]) if bb else 100.0
    except Exception:
        span = 100.0
    tol = max(span / 800.0, 1e-3)
    out = []                                                  # [[rgb, cs]] with later ones on top
    for e in shapes:
        if str(e.values.get("visibility", "")).lower() == "hidden" or str(e.values.get("display", "")).lower() == "none":
            continue
        path = SvgPath(e)
        subs = [_points(sp, tol) for sp in path.as_subpaths()]
        subs = [(p, c) for p, c in subs if len(p) >= 2]
        if not subs:
            continue
        found = []
        fill = _rgb(e.fill)
        if fill is not None:
            rings = [p for p, _ in subs if len(p) >= 3]
            if rings:
                rule = EVENODD if str(e.values.get("fill-rule", "")).lower() == "evenodd" else NONZERO
                found.append((fill, CS(rings, rule)))
        stroke = _rgb(e.stroke)
        width = float(getattr(e, "implicit_stroke_width", None) or getattr(e, "stroke_width", 0) or 0)
        if stroke is not None and width > 0:
            parts = [_capsules(p, c, width / 2) for p, c in subs]
            parts = [q for q in parts if not q.is_empty()]
            if parts:
                cs = parts[0]
                for q in parts[1:]:
                    cs = cs + q
                found.append((stroke, cs))
        for rgb, cs in found:
            if cs.is_empty():
                continue
            for item in out:
                item[1] = item[1] - cs
            out.append([rgb, cs])
    merged = {}
    order = []
    for rgb, cs in out:
        if cs.is_empty() or cs.area() < (span * 0.002) ** 2:
            continue
        key = rgb
        if key in merged:
            merged[key] = merged[key] + cs
        else:
            merged[key] = cs
            order.append(key)
    result = [(k, merged[k]) for k in order]
    if not result:
        raise ValueError("That drawing has no coloured shapes I can use (everything is see-through or has no colour).")
    return result


def picture_of(found, longest_px=1400) -> Image.Image:
    """A picture of the colour areas, on a see-through background."""
    lo = np.min([cs.bounds()[:2] for _, cs in found], axis=0)
    hi = np.max([cs.bounds()[2:] for _, cs in found], axis=0)
    w, h = hi - lo
    k = (longest_px - 20) / max(w, h, 1e-9)
    W, H = int(w * k) + 20, int(h * k) + 20
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for rgb, cs in found:
        mask = Image.new("1", (W, H), 0)
        for poly in cs.to_polygons():
            one = Image.new("1", (W, H), 0)
            ImageDraw.Draw(one).polygon([(10 + (x - lo[0]) * k, 10 + (hi[1] - y) * k) for x, y in poly], fill=1)
            mask = Image.fromarray(np.asarray(mask) ^ np.asarray(one))
        im.paste((*rgb, 255), (0, 0), mask)
    return im


def keep_drawing(folder, file_name, data: bytes) -> str:
    """Keep a drawing in the project's pictures folder, with a picture of it beside it. Returns the picture's name."""
    found = layers(data)
    stem = re.sub(r"[^A-Za-z0-9_\- ]+", "", Path(str(file_name)).stem).strip()[:40] or "drawing"
    pics = Path(folder) / "pictures"
    pics.mkdir(parents=True, exist_ok=True)
    name, n = stem, 2
    while (pics / f"{name}.png").exists() or (pics / f"{name}.svg").exists():
        name, n = f"{stem}_{n}", n + 1
    (pics / f"{name}.svg").write_bytes(data)
    picture_of(found).save(pics / f"{name}.png")
    return f"{name}.png"


def drawing_for(picture_path):
    """The drawing a picture was made from, if it was one."""
    if picture_path is None:
        return None
    svg = Path(picture_path).with_suffix(".svg")
    return svg if svg.exists() else None


def _nearest_merge(found, most):
    """Join the closest colours until there are no more than `most`, keeping the colour of the bigger area."""
    found = [[np.array(rgb, float), cs, cs.area()] for rgb, cs in found]
    while len(found) > most:
        best = None
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                d = float(np.sum((found[i][0] - found[j][0]) ** 2))
                if best is None or d < best[0]:
                    best = (d, i, j)
        _, i, j = best
        keep, drop = (i, j) if found[i][2] >= found[j][2] else (j, i)
        found[keep][1] = found[keep][1] + found[drop][1]
        found[keep][2] += found[drop][2]
        found.pop(drop)
    return [(tuple(int(v) for v in rgb), cs) for rgb, cs, _ in found]


def analyse(svg_path, size_mm, n_colours, leave_out_white=False):
    """The drawing ready for the picture tools, the same shape of answer as the puzzle engine's: the outline, one colour
    area per filament, the colours, and notes. Scaled so its longest side is size_mm."""
    from . import colors
    found = layers(Path(svg_path).read_bytes())
    notes = []
    if leave_out_white:
        kept = [(rgb, cs) for rgb, cs in found if min(rgb) < 235]
        if kept and len(kept) < len(found):
            notes.append("The white parts of the drawing are left out.")
            found = kept
    if len(found) > n_colours:
        notes.append(f"The drawing has {len(found)} colours; similar ones are joined to make {n_colours}.")
        found = _nearest_merge(found, n_colours)
    lo = np.min([cs.bounds()[:2] for _, cs in found], axis=0)
    hi = np.max([cs.bounds()[2:] for _, cs in found], axis=0)
    k = size_mm / max(hi - lo)
    mid = (lo + hi) / 2
    regions = [cs.translate((-mid[0], -mid[1])).scale((k, k)) for _, cs in found]
    outline = regions[0]
    for r in regions[1:]:
        outline = outline + r
    # tiny gaps between touching shapes would leave hairline slits: close them up
    outline = outline.offset(0.15, manifold3d.JoinType.Round).offset(-0.15, manifold3d.JoinType.Round)
    rgb = [list(map(float, c)) for c, _ in found]
    return {"outline": outline, "regions": regions, "palette": [colors.to_hex(c) for c in rgb], "rgb": rgb, "notes": notes,
            "pieces": []}
