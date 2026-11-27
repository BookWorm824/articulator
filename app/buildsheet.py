"""A build sheet: one or two printable pages (PDF) about a finished part (CAD studio A7).

Page 1: a three-quarter picture, front, side and top views with the overall sizes marked, and the parts list (each print
file, its size, how much it holds and roughly what it weighs in PLA). Then the notes and every check. It is paperwork to
help you print and put it together, never a certificate of anything.

The pictures are drawn here with plain shading (no 3D card needed): every triangle is turned to the view, sorted back to
front and filled, lit from the upper left.
"""
from __future__ import annotations

import datetime
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE = (1240, 1754)                   # A4 at 150 dots per inch
BACK = (255, 255, 255)
INK = (52, 38, 30)
SOFT = (130, 116, 104)
ACCENT = (200, 92, 52)
BODY = np.array([196, 205, 218], dtype=float)
MOST_TRIANGLES = 40000
PLA = 1.24


def _font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _view_matrix(turn_deg, tilt_deg):
    """Rows: screen right, screen up, towards the viewer. turn = round the upright; tilt = looking down from level."""
    t, a = math.radians(turn_deg), math.radians(tilt_deg)
    spin = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    tip = np.array([[1, 0, 0], [0, math.sin(a), math.cos(a)], [0, -math.cos(a), math.sin(a)]])
    return tip @ spin


def render(verts, faces, size, turn=-35.0, tilt=28.0, colour=BODY):
    """A shaded picture (RGBA, see-through background) of the mesh, fitted into size (w, h). Returns (image, mm per pixel,
    the picture's mm box in view coordinates)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    if len(f) > MOST_TRIANGLES:
        try:
            from . import repair
            v, f = repair._decimate(v, f, MOST_TRIANGLES)
        except Exception:                                   # noqa: BLE001 - draw every other triangle instead
            f = f[:: int(math.ceil(len(f) / MOST_TRIANGLES))]
    R = _view_matrix(turn, tilt)
    p = v @ R.T
    lo, hi = p.min(axis=0), p.max(axis=0)
    w, h = size
    span = np.maximum(hi[:2] - lo[:2], 1e-6)
    k = min((w - 16) / span[0], (h - 16) / span[1])
    ox = (w - span[0] * k) / 2 - lo[0] * k
    oy = (h + span[1] * k) / 2 + lo[1] * k
    tri = p[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.45, 0.55, 0.7])
    light /= np.linalg.norm(light)
    lit = 0.38 + 0.62 * np.clip(n @ light, 0, 1) + 0.12 * np.clip(n[:, 2], 0, 1)
    order = np.argsort(tri[:, :, 2].mean(axis=1))            # back to front
    im = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in order:
        if n[i, 2] <= 0:
            continue
        pts = [((x * k + ox) * 2, (oy - y * k) * 2) for x, y, _ in tri[i]]
        c = tuple(int(min(255, x)) for x in colour * lit[i]) + (255,)
        d.polygon(pts, fill=c, outline=c)
    return im.resize((w, h), Image.LANCZOS), 1 / k, (lo, hi)


def _arrow(d, a, b, text, font, side="below"):
    d.line([a, b], fill=ACCENT, width=2)
    for p, q in ((a, b), (b, a)):
        ang = math.atan2(q[1] - p[1], q[0] - p[0])
        for s in (0.45, -0.45):
            d.line([p, (p[0] + 12 * math.cos(ang + s), p[1] + 12 * math.sin(ang + s))], fill=ACCENT, width=2)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    tw = d.textlength(text, font=font)
    if side == "below":
        d.text((mx - tw / 2, my + 6), text, fill=ACCENT, font=font)
    else:
        d.text((mx + 8, my - 12), text, fill=ACCENT, font=font)


def _ortho(verts, faces, box, view, label, page, font, small):
    """One flat view (front, side or top) in a box on the page, with its two sizes marked."""
    x0, y0, w, h = box
    turn, tilt = {"front": (0.0, 0.0), "side": (-90.0, 0.0), "top": (0.0, 90.0)}[view]
    im, mm, (lo, hi) = render(verts, faces, (w - 70, h - 70), turn, tilt)
    page.paste(im, (x0 + 10, y0 + 30), im)
    d = ImageDraw.Draw(page)
    d.text((x0 + 10, y0), label, fill=INK, font=font)
    # the drawn picture's edges on the page
    span = (hi - lo)[:2] / mm
    left = x0 + 10 + ((w - 70) - span[0]) / 2
    top = y0 + 30 + ((h - 70) - span[1]) / 2
    _arrow(d, (left, top + span[1] + 18), (left + span[0], top + span[1] + 18), f"{hi[0] - lo[0]:.1f} mm", small)
    _arrow(d, (left + span[0] + 18, top), (left + span[0] + 18, top + span[1]), f"{hi[1] - lo[1]:.1f} mm", small, side="right")


def _wrap(d, text, font, width):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if d.textlength(cur + " " + w if cur else w, font=font) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cur + " " + w if cur else w
    if cur:
        lines.append(cur)
    return lines


def make(path, title, verts, faces, parts, notes, checklist):
    """Write the build sheet PDF. parts = [{name, size [w, d, h], volume_cm3}]; checklist = [{level, title, text}]."""
    pages = [Image.new("RGB", PAGE, BACK)]
    d = ImageDraw.Draw(pages[0])
    big, mid, body, small = _font(46, True), _font(28, True), _font(22), _font(19)
    d.text((70, 60), title, fill=INK, font=big)
    d.text((70, 122), f"Build sheet · {datetime.date.today():%d %B %Y} · made with Articulator", fill=SOFT, font=small)
    v = np.asarray(verts, dtype=np.float64)
    size = v.max(axis=0) - v.min(axis=0)
    d.text((70, 156), f"Overall {size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm (width × depth × height)", fill=INK, font=body)
    iso, _, _ = render(v, faces, (1100, 620))
    pages[0].paste(iso, (70, 200), iso)
    for i, (view, label) in enumerate((("front", "From the front"), ("side", "From the side"), ("top", "From above"))):
        _ortho(v, faces, (70 + i * 375, 840, 360, 330), view, label, pages[0], mid, small)
    y = 1200
    d.text((70, y), "Parts to print", fill=INK, font=mid)
    y += 44
    for col, x in (("File", 70), ("Size (mm)", 560), ("Holds", 860), ("About", 1040)):
        d.text((x, y), col, fill=SOFT, font=small)
    y += 30
    for prt in parts[:14]:
        w, dd, h = prt["size"]
        d.text((70, y), str(prt["name"])[:40], fill=INK, font=body)
        d.text((560, y), f"{w:.1f} × {dd:.1f} × {h:.1f}", fill=INK, font=body)
        d.text((860, y), f"{prt['volume_cm3']:.1f} cm³", fill=INK, font=body)
        d.text((1040, y), f"{prt['volume_cm3'] * PLA:.0f} g", fill=INK, font=body)
        y += 32
    d.text((70, y + 6), "Weights are for PLA printed solid; your slicer's infill makes them lighter.", fill=SOFT, font=small)
    # notes and checks: on this page if they fit, otherwise on a second one
    lines = [("Notes", None)] + [(n, "note") for n in notes] + [("Checks", None)] + \
            [(f"{c['title']}: {c['text']}", c.get("level") or c.get("state")) for c in checklist]
    y += 50
    page, d = pages[0], ImageDraw.Draw(pages[0])
    for text, kind in lines:
        rows = [text] if kind is None else _wrap(d, text, body, PAGE[0] - 190)
        need = 44 if kind is None else 30 * len(rows) + 8
        if y + need > PAGE[1] - 90:
            page = Image.new("RGB", PAGE, BACK)
            pages.append(page)
            d = ImageDraw.Draw(page)
            d.text((70, 60), title + " (continued)", fill=INK, font=mid)
            y = 120
        if kind is None:
            d.text((70, y), text, fill=INK, font=mid)
            y += 44
            continue
        if kind == "pass":                                  # a tick, drawn (not every font has one)
            d.line([(80, y + 15), (87, y + 23), (100, y + 6)], fill=(60, 140, 80), width=4)
        else:
            mark, colour = {"warn": ("!", ACCENT), "fail": ("X", (200, 50, 40))}.get(kind, ("•", SOFT))
            d.text((84, y), mark, fill=colour, font=_font(22, True))
        for r in rows:
            d.text((115, y), r, fill=INK, font=body)
            y += 30
        y += 8
    for pg in pages:
        ImageDraw.Draw(pg).text((70, PAGE[1] - 60), "This is a build sheet to help you print and put it together. It is not a safety test or a certificate.",
                                fill=SOFT, font=small)
    pages[0].save(path, "PDF", resolution=150, save_all=True, append_images=pages[1:])
    return path


def parts_of(pieces, names=None):
    out = []
    for i, p in enumerate(pieces):
        b = p.bounding_box()
        out.append({"name": (names[i] if names and i < len(names) else f"Part {i + 1}"), "size": [b[3] - b[0], b[4] - b[1], b[5] - b[2]],
                    "volume_cm3": p.volume() / 1000})
    return out
