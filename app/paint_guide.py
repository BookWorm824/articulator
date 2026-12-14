"""A paint-it-yourself guide for anything made with a tool (Build list 28, from Reel 21's paint-your-own kit).

Any tool's model already knows its colours (its filaments). This turns them into a printable guide for a model printed in
ONE light colour and painted by hand:

  Page 1   a full-colour picture of the finished thing (the reward, shown first), the paints as numbered swatches (a
           plain colour name and the nearest everyday craft-paint name), and the note "print it in one light colour,
           then paint: 1 = ..., 2 = ...".
  Page 2+  the model as a clean line drawing from fixed views (front and back, from above when that helps): every colour
           area outlined on white with its number inside; areas too small for a number get a leader line, and bits too
           small for that are left to the colour picture.

How the drawing is made: the model is drawn with every filament as a flat number (no shading) from each view, the
edges between numbers are traced into dark outlines, and folds and overlaps of the shape become thin grey lines so it
still reads as the thing itself. Numbers go at the roomiest spot of each area.

Paint names are generic colour names only ("sky blue", "leaf green"): never a brand. It is a painting guide, nothing
more: it makes no promise about paints or about the toy.

The server calls for_project(); tests and pictures use for_template().
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 200
PAGE = (1654, 2339)                    # A4 at 200 dots per inch
M = 110                                # page margin
INK = (38, 30, 26)
SOFT = (118, 108, 100)
FORM = (176, 170, 164)                 # the thin lines that show the shape (folds, overlaps)
PANEL = (247, 243, 236)
SS = 2                                 # drawings are traced at twice the printed size, then made smaller
BIG_NUMBER, SMALL_NUMBER = 34, 24      # number sizes on the drawing, in dots (about 4.3 and 3 mm on paper)
SPECK = 150                            # areas smaller than this many dots (about 2.4 square mm on paper) get no number
MOST_LEADERS = 3                       # leader lines per colour per view (the biggest small areas)
SPREAD = 250                           # numbers in the same area are at least this many dots apart
MOST_NUMBERS = 40                      # numbers per colour per view
CAPTION = 62                           # room above each drawing for its name
FILE = "paint_guide"

# Everyday craft-paint colours: generic names only, never a brand.
PAINTS = [
    ("white", "#ffffff"), ("cream", "#f3e9d2"), ("ivory", "#f4f1e8"), ("light grey", "#c9cdd2"), ("grey", "#8e9499"),
    ("charcoal grey", "#3d4347"), ("black", "#161616"),
    ("bright red", "#d62828"), ("tomato red", "#e23d36"), ("brick red", "#a63d2f"), ("burgundy", "#7a1f33"),
    ("coral", "#f2625c"), ("rose pink", "#e58aa5"), ("baby pink", "#f6b8cf"), ("candy pink", "#f47fb0"),
    ("raspberry pink", "#d9578b"),
    ("burnt orange", "#c65d21"), ("bright orange", "#f28a2e"), ("pumpkin orange", "#f26b38"), ("peach", "#f6bf9a"),
    ("terracotta", "#b95f43"),
    ("lemon yellow", "#f7e04b"), ("sunshine yellow", "#f7c92e"), ("butter yellow", "#f2d36b"), ("mustard yellow", "#c99a2e"),
    ("lime green", "#9bcf3f"), ("apple green", "#6eae45"), ("leaf green", "#39a75a"), ("forest green", "#24603a"),
    ("olive green", "#78866b"), ("sage green", "#a9bfa0"), ("mint green", "#a8cfb2"),
    ("teal", "#2f6f73"), ("turquoise", "#34a7a1"), ("aqua", "#7fd1d1"),
    ("sky blue", "#78b7d0"), ("baby blue", "#b5d8ee"), ("bright blue", "#2e6fdb"), ("denim blue", "#4f6f96"),
    ("navy blue", "#243a63"), ("slate blue", "#557579"), ("midnight blue", "#263f5a"),
    ("lilac", "#b7a4d6"), ("lavender", "#cdbde8"), ("violet", "#8656c9"), ("royal purple", "#6546b8"), ("plum", "#5e3a6e"),
    ("sand", "#d8c29d"), ("tan", "#cbb99a"), ("caramel brown", "#c98945"), ("chestnut brown", "#7a5238"),
    ("chocolate brown", "#5a3a26"), ("dark brown", "#3b2a1e"), ("blue-black", "#28343b"),
]

VIEW_NAMES = {"front": "From the front", "back": "From the back", "above": "From above", "below": "From underneath",
              "left": "From the left side", "right": "From the right side"}


# ----------------------------------------------------------------------------
# Colours and their names
# ----------------------------------------------------------------------------
def _rgb(hex_):
    h = str(hex_).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (150, 150, 150)


def _lab(rgb):
    from skimage.color import rgb2lab
    return rgb2lab(np.asarray(rgb, dtype=float).reshape(1, 1, 3) / 255.0).reshape(3)


_PAINT_LAB = None


def _paint_table():
    global _PAINT_LAB
    if _PAINT_LAB is None:
        _PAINT_LAB = np.array([_lab(_rgb(h)) for _, h in PAINTS])
    return _PAINT_LAB


def plain_name(hex_):
    """A plain everyday word for a colour: "light blue", "dark green", "cream"."""
    import colorsys
    r, g, b = (c / 255.0 for c in _rgb(hex_))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360
    if s < 0.10 or v < 0.12:
        return "white" if v > 0.92 else "light grey" if v > 0.7 else "grey" if v > 0.42 else "dark grey" if v > 0.2 else "black"
    if s < 0.24 and v > 0.86 and 15 <= h <= 70:
        return "cream"
    if s < 0.24 and v > 0.9:
        return "off-white"
    if 12 <= h < 48 and (v < 0.62 or (s < 0.7 and v < 0.88)):
        return "dark brown" if v < 0.42 else "light brown" if v > 0.72 else "brown"
    if (h >= 335 or h < 12) and v < 0.55 and s < 0.6:
        return "dark brown"
    if h >= 345 or h < 12:
        base = "pink" if (v > 0.85 and s < 0.5) else "red"
    elif h < 40:
        base = "orange"
    elif h < 68:
        base = "yellow"
    elif h < 165:
        base = "green"
    elif h < 186:
        base = "blue-green"
    elif h < 258:
        base = "blue"
    elif h < 292:
        base = "purple"
    else:
        base = "pink"
    if base in ("yellow", "orange", "pink"):
        return ("pale " if s < 0.45 and v > 0.8 else "dark " if v < 0.6 else "") + base
    return ("light " if (v > 0.78 and s < 0.5) else "dark " if v < 0.5 else "") + base


def paint_names(hexes):
    """The nearest everyday craft-paint name for each colour. Two different colours never get the same words: the
    second takes its next-nearest name, or the same name with "a little lighter/darker"."""
    table = _paint_table()
    labs = [_lab(_rgb(h)) for h in hexes]
    dist = [np.linalg.norm(table - lab, axis=1) for lab in labs]
    order = sorted(range(len(hexes)), key=lambda i: float(dist[i].min()))       # the best matches choose first
    used, out = {}, [None] * len(hexes)
    for i in order:
        ranked = np.argsort(dist[i])
        best = int(ranked[0])
        pick = next((int(j) for j in ranked[:4] if int(j) not in used and dist[i][j] <= dist[i][best] + 10.0), None)
        if pick is None:                                     # nothing else is close: the same paint, mixed a little
            other = labs[used[best]]
            lighter = labs[i][0] >= other[0]
            out[i] = f"{PAINTS[best][0]}, a little {'lighter' if lighter else 'darker'}"
            if out[i] in out[:i] + out[i + 1:]:
                out[i] = f"{PAINTS[best][0]}, {'lighter' if lighter else 'darker'} still"
            continue
        used[pick] = i
        out[i] = PAINTS[pick][0]
    return out


def legend_for(slots, colours):
    """The numbered paints: one for each different colour among the slots used. [{number, slots, hex, name, paint, bare}]"""
    from . import colors
    groups = {}
    for slot in sorted(slots):
        hex_ = str(colours[slot - 1] if slot - 1 < len(colours) else colors.SLOT_COLORS[(slot - 1) % 8]).lower()
        groups.setdefault(hex_, []).append(int(slot))
    hexes = list(groups)
    paints = paint_names(hexes)
    out = []
    for n, (hex_, paint) in enumerate(zip(hexes, paints), 1):
        lab = _lab(_rgb(hex_))
        out.append({"number": n, "slots": groups[hex_], "hex": hex_, "name": plain_name(hex_), "paint": paint,
                    "bare": bool(lab[0] > 88 and math.hypot(lab[1], lab[2]) < 14)})
    return out


# ----------------------------------------------------------------------------
# Drawing the model: flat numbers for the tracing, soft shading for the colour picture
# ----------------------------------------------------------------------------
def _view_matrix(turn_deg, tilt_deg):
    """Rows: page right, page up, towards the viewer. turn = round the upright; tilt = looking down from level."""
    t, a = math.radians(turn_deg), math.radians(tilt_deg)
    spin = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    tip = np.array([[1, 0, 0], [0, math.sin(a), math.cos(a)], [0, -math.cos(a), math.sin(a)]])
    return tip @ spin


class Scene:
    """The model as one mesh, each face knowing its filament, its piece and which way its corners face."""

    def __init__(self, verts, faces, slot_of_point):
        self.v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        slot_of_point = np.asarray(slot_of_point)
        tri = self.v[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n, axis=1)
        longest = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(axis=1)
        real = area > 1e-12
        f, n, area, longest = f[real], n[real], area[real], longest[real]
        fn = n / area[:, None]
        vn = np.zeros_like(self.v)
        for i in range(3):
            np.add.at(vn, f[:, i], n)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        corner = vn[f]                                              # smooth where the surface curves...
        needle = area < 1e-5 * longest ** 2
        sharp = (np.einsum("fcd,fd->fc", corner, fn) < math.cos(math.radians(30))) & ~needle[:, None]
        self.corner = np.where(sharp[:, :, None], fn[:, None, :], corner)   # ...and crisp at a real corner
        self.f = f
        self.slot = slot_of_point[f[:, 0]].astype(np.int64)
        fmin, fmax = f.min(axis=1), f.max(axis=1)                   # pieces follow one another in the mesh
        before = np.concatenate([[-1], np.maximum.accumulate(fmax)[:-1]])
        piece = np.cumsum(fmin > before) - 1
        change = np.concatenate([[True], (self.slot[1:] != self.slot[:-1]) & (piece[1:] != piece[:-1])])
        self.run = np.cumsum(change) - 1                            # runs of pieces on the same filament, in making order
        self.slots = sorted(int(s) for s in np.unique(self.slot))
        self.lo, self.hi = self.v.min(axis=0), self.v.max(axis=0)
        self.span = self.hi - self.lo

    def seen(self, turn, tilt, box, pad):
        """Faces turned towards the viewer, on the page: (corners in dots with nearness, corner directions, slot, run, dots per mm)."""
        R = _view_matrix(turn, tilt)
        p = self.v @ R.T
        lo, hi = p.min(axis=0), p.max(axis=0)
        W, H = box
        k = min(W * (1 - 2 * pad) / max(hi[0] - lo[0], 1e-6), H * (1 - 2 * pad) / max(hi[1] - lo[1], 1e-6))
        tri = p[self.f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        keep = n[:, 2] > 1e-12
        if not keep.any():
            return None
        tri, cn, slot, run = tri[keep], self.corner[keep] @ R.T, self.slot[keep], self.run[keep]
        cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        dots = np.stack([W / 2 + (tri[:, :, 0] - cx) * k, H / 2 - (tri[:, :, 1] - cy) * k], axis=2)
        near = tri[:, :, 2] + (run * 0.004)[:, None]
        return dots, near, cn, slot, k


def _raster(dots, near, W, H, give=0.1, most=3_000_000):
    """Which face shows at every dot of a W x H page (-1 = none) and how near it is there. dots: each face's three
    corners on the page; near: how near each corner is. Row by row, every face at once, the nearest face winning."""
    x, y = dots[:, :, 0], dots[:, :, 1]
    d1x, d1y, d2x, d2y = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0], x[:, 2] - x[:, 0], y[:, 2] - y[:, 0]
    det = d1x * d2y - d2x * d1y
    q1, q2 = near[:, 1] - near[:, 0], near[:, 2] - near[:, 0]
    thin = np.abs(det) < 0.05                                    # a sliver: one nearness all over, or it runs away
    safe = np.where(thin, 1.0, det)
    zx, zy = np.where(thin, 0.0, (q1 * d2y - q2 * d1y) / safe), np.where(thin, 0.0, (q2 * d1x - q1 * d2x) / safe)
    z0 = np.where(thin, near.mean(axis=1), near[:, 0])
    zlo, zhi = near.min(axis=1), near.max(axis=1)
    ymin, ymax, xmin, xmax = y.min(axis=1), y.max(axis=1), x.min(axis=1), x.max(axis=1)
    r0, r1 = np.ceil(ymin - 0.5 - give).astype(np.int64), np.floor(ymax - 0.5 + give).astype(np.int64)
    on = (r1 >= 0) & (r0 <= H - 1) & (xmax >= 0) & (xmin <= W) & (np.abs(det) > 1e-9)
    r0, r1 = np.clip(r0, 0, H - 1), np.clip(r1, 0, H - 1)
    rows = np.where(on, np.maximum(r1 - r0 + 1, 0), 0)
    best = np.full(W * H, -np.inf)
    who = np.full(W * H, -1, dtype=np.int64)
    ends = np.cumsum(rows)
    start = 0
    F = len(rows)
    while start < F:                                             # some faces at a time, to keep the memory small
        stop = int(np.searchsorted(ends, (ends[start - 1] if start else 0) + 400_000, side="right"))
        stop = min(F, max(stop, start + 1))
        fr = np.arange(start, stop)
        nr = rows[start:stop]
        start = stop
        if not nr.sum():
            continue
        f = np.repeat(fr, nr)
        row = r0[f] + (np.arange(len(f)) - np.repeat(np.cumsum(nr) - nr, nr))
        yc = np.clip(row + 0.5, ymin[f], ymax[f])
        xl, xr = np.full(len(f), np.inf), np.full(len(f), -np.inf)
        for e in range(3):
            xa, ya, xb, yb = x[f, e], y[f, e], x[f, (e + 1) % 3], y[f, (e + 1) % 3]
            dy = yb - ya
            ok = (yc - ya) * (yc - yb) <= 0
            level = dy == 0
            xc = xa + np.where(level, 0.0, (yc - ya) / np.where(level, 1.0, dy)) * (xb - xa)
            lo_, hi_ = np.where(level, np.minimum(xa, xb), xc), np.where(level, np.maximum(xa, xb), xc)
            xl, xr = np.where(ok, np.minimum(xl, lo_), xl), np.where(ok, np.maximum(xr, hi_), xr)
        c0 = np.clip(np.ceil(xl - 0.5 - give), 0, W).astype(np.int64)
        c1 = np.clip(np.floor(xr - 0.5 + give), -1, W - 1).astype(np.int64)
        n = np.maximum(c1 - c0 + 1, 0)
        n[~np.isfinite(xl)] = 0
        cum = np.cumsum(n)
        a = 0
        while a < len(n):
            b = int(np.searchsorted(cum, (cum[a - 1] if a else 0) + most, side="right"))
            b = min(len(n), max(b, a + 1))
            nn = n[a:b]
            if nn.sum():
                pair = np.repeat(np.arange(a, b), nn)
                col = c0[pair] + (np.arange(len(pair)) - np.repeat(np.cumsum(nn) - nn, nn))
                ff, rr = f[pair], row[pair]
                z = z0[ff] + zx[ff] * (col + 0.5 - x[ff, 0]) + zy[ff] * (rr + 0.5 - y[ff, 0])
                z = np.clip(z, zlo[ff], zhi[ff])
                at = rr * W + col
                better = z > best[at]
                at, z, ff = at[better], z[better], ff[better]
                order = np.argsort(z, kind="stable")             # where two faces want the same dot, the nearer is put last
                at, z, ff = at[order], z[order], ff[order]
                best[at], who[at] = z, ff
            a = b
    return who.reshape(H, W), best.reshape(H, W)


def _across(who, dots, values):
    """A value known at each face's corners (F, 3, C), worked out at every dot that shows a face: (H, W, C)."""
    H, W = who.shape
    ys, xs = np.nonzero(who >= 0)
    f = who[ys, xs]
    x, y = dots[:, :, 0], dots[:, :, 1]
    d1x, d1y, d2x, d2y = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0], x[:, 2] - x[:, 0], y[:, 2] - y[:, 0]
    det = d1x * d2y - d2x * d1y
    thin = np.abs(det) < 0.05
    safe = np.where(thin, 1.0, det)
    px, py = xs + 0.5 - x[f, 0], ys + 0.5 - y[f, 0]
    u = np.where(thin[f], 1 / 3, (px * d2y[f] - py * d2x[f]) / safe[f])
    v = np.where(thin[f], 1 / 3, (py * d1x[f] - px * d1y[f]) / safe[f])
    u, v = np.clip(u, 0, 1), np.clip(v, 0, 1)
    over = np.maximum(u + v, 1.0)
    u, v = u / over, v / over
    out = np.zeros((H, W, values.shape[2]), dtype=np.float32)
    out[ys, xs] = values[f, 0] * (1 - u - v)[:, None] + values[f, 1] * u[:, None] + values[f, 2] * v[:, None]
    return out


def colour_picture(scene, colours, size, turn=None, tilt=None):
    """The finished thing in its colours, softly shaded (RGBA, see-through background)."""
    from . import colors
    flat = _flatness(scene)
    turn = -(14 + 14 * min(1.0, scene.span[1] / max(scene.span[0], 1e-6))) * (0.35 + 0.65 * flat) if turn is None else turn
    tilt = 28 + 30 * (1 - flat) if tilt is None else tilt
    W, H = size[0] * SS, size[1] * SS
    got = scene.seen(turn, tilt, (W, H), 0.06)
    if got is None:
        return Image.new("RGBA", size, (0, 0, 0, 0))
    dots, near, cn, slot, _ = got
    who, _ = _raster(dots, near, W, H)
    there = who >= 0
    n = _across(who, dots, cn)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    light = np.array([-0.45, 0.55, 0.7], dtype=np.float32)
    light /= np.linalg.norm(light)
    fill = np.array([0.75, 0.2, 0.6], dtype=np.float32)
    fill /= np.linalg.norm(fill)
    half = light + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half /= np.linalg.norm(half)
    lit = np.clip(n @ light, 0, 1) + 0.2 * np.clip(n @ fill, 0, 1)
    table = np.array([_rgb(colours[s - 1] if s - 1 < len(colours) else colors.SLOT_COLORS[(s - 1) % 8]) for s in range(1, 9)], dtype=np.float32)
    rgb = table[np.clip(slot, 1, 8)[np.where(there, who, 0)] - 1]
    gloss = 26.0 * (0.4 + 0.6 * rgb.max(axis=2) / 255.0)
    shade = np.clip(rgb * (0.52 + 0.54 * lit)[:, :, None] + (gloss * np.clip(n @ half, 0, 1) ** 28)[:, :, None], 0, 255)
    page = np.zeros((H, W, 4), dtype=np.uint8)
    page[:, :, :3] = np.where(there[:, :, None], shade, 0).astype(np.uint8)
    page[:, :, 3] = np.where(there, 255, 0)
    im = Image.fromarray(page, "RGBA")
    from PIL import ImageChops, ImageFilter
    alpha = im.getchannel("A")
    shadow = ImageChops.offset(alpha, int(W * 0.01), int(H * 0.022)).filter(ImageFilter.GaussianBlur(W * 0.011))
    under = Image.new("RGBA", (W, H), (60, 44, 34, 0))
    under.putalpha(shadow.point(lambda a_: int(a_ * 0.3)))
    return Image.alpha_composite(under, im).resize(size, Image.LANCZOS)


def _flatness(scene):
    """0 = lies flat (a sign), 1 = stands up (a figure); in between for boxy things."""
    tall = scene.span[2] / max(scene.span[0], scene.span[1], 1e-6)
    return min(1.0, max(0.0, (tall - 0.14) / (0.62 - 0.14)))


def _font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, int(size))
        except OSError:
            continue
    return ImageFont.load_default()


def _line(mask, width):
    """A smooth line of the given width (in dots) along the marked dots: how much ink at each dot, 0 to 1."""
    from scipy import ndimage
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    far = ndimage.distance_transform_edt(~mask)
    return np.clip(width / 2 + 0.5 - far, 0, 1).astype(np.float32)


def trace(scene, key, turn, tilt, box, number_of_slot):
    """One view as a numbered line drawing. Returns {"key", "name", "image", "ids", "labels", "slots", "skipped"}:
    ids is the filament at every dot of the picture (0 = paper), labels are the numbers put on it."""
    from scipy import ndimage
    W, H = box[0] * SS, box[1] * SS
    got = scene.seen(turn, tilt, (W, H), 0.09)
    empty = {"key": key, "name": VIEW_NAMES[key], "image": Image.new("RGB", box, (255, 255, 255)), "ids": np.zeros((box[1], box[0]), np.uint8),
             "labels": [], "slots": [], "skipped": 0, "areas": {}, "bbox": (0, 0, box[0], box[1])}
    if got is None:
        return empty
    dots, near, cn, slot, k = got
    flat_n = cn.mean(axis=1)
    flat_n /= np.maximum(np.linalg.norm(flat_n, axis=1, keepdims=True), 1e-12)
    who, depth = _raster(dots, near, W, H)
    drawn = who >= 0
    if not drawn.any():
        return empty
    ys_, xs_ = np.nonzero(drawn.any(axis=1))[0], np.nonzero(drawn.any(axis=0))[0]
    edge = 8 * SS                                                   # only the part of the page the model is on is worked on
    oy, ox = max(0, ys_[0] - edge) // SS * SS, max(0, xs_[0] - edge) // SS * SS
    ey, ex = min(H, -(-(ys_[-1] + edge + 1) // SS) * SS), min(W, -(-(xs_[-1] + edge + 1) // SS) * SS)
    who, depth, drawn = who[oy:ey, ox:ex], depth[oy:ey, ox:ex], drawn[oy:ey, ox:ex]
    H, W = who.shape
    at = np.where(drawn, who, 0)
    raw = np.where(drawn, slot[at], 0).astype(np.uint8)
    # tidy the areas: each dot takes the filament most common round it, so edges come out smooth, not stepped
    best, ids = np.zeros((H, W), np.float32), np.zeros((H, W), np.uint8)
    for s in [0] + [int(x) for x in np.unique(raw) if x]:
        share = ndimage.gaussian_filter((raw == s).astype(np.float32), 1.1 * SS)
        better = share > best
        best[better], ids[better] = share[better], s
    there = ids > 0
    nx, ny, nz = (np.where(drawn, flat_n[at, i], 0.0).astype(np.float32) for i in range(3))
    depth = np.where(drawn, depth, 0.0)
    edge_out, edge_col, edge_form = np.zeros((H, W), bool), np.zeros((H, W), bool), np.zeros((H, W), bool)
    for axis in (0, 1):
        a = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        differ = ids[a] != ids[b]
        outer = differ & ((ids[a] == 0) | (ids[b] == 0))
        edge_out[a] |= outer
        edge_col[a] |= differ & ~outer
        same = (ids[a] == ids[b]) & there[a] & drawn[a] & drawn[b]
        turn_ = nx[a] * nx[b] + ny[a] * ny[b] + nz[a] * nz[b] < math.cos(math.radians(38))
        steep = np.maximum(np.minimum(nz[a], nz[b]), 0.12)
        jump = np.abs(depth[a] - depth[b]) > (2.6 / steep + 1.0) / k + 0.35
        edge_form[a] |= same & (turn_ | jump)
    edge_form &= ndimage.binary_erosion(there, iterations=2 * SS)
    model_dots = max(1, int(there.sum()))
    if edge_form.sum() > 0.05 * model_dots:                          # a busy surface (a weave, a texture): leave its folds out
        edge_form[:] = False
    ink = np.maximum(_line(edge_out, 4.6 * SS), _line(edge_col, 3.2 * SS))
    grey = _line(edge_form, 1.5 * SS) * (1 - ink)
    pic = np.full((H, W, 3), 255.0, dtype=np.float32)
    pic = pic * (1 - grey[:, :, None]) + np.array(FORM, dtype=np.float32) * grey[:, :, None]
    pic = pic * (1 - ink[:, :, None]) + np.array(INK, dtype=np.float32) * ink[:, :, None]
    image = Image.new("RGB", box, (255, 255, 255))
    image.paste(Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8), "RGB").resize((W // SS, H // SS), Image.LANCZOS), (ox // SS, oy // SS))

    # where the numbers go: the roomiest spot of each area
    found = []                                                      # (slot, area in printed dots, room in printed dots, x, y)
    for s in [int(x) for x in np.unique(ids) if x]:
        marks, count = ndimage.label(ids == s)
        if not count:
            continue
        for n, where in enumerate(ndimage.find_objects(marks), 1):
            if where is None:
                continue
            y0, x0 = max(0, where[0].start - 1), max(0, where[1].start - 1)
            patch = np.pad(marks[y0:where[0].stop + 1, x0:where[1].stop + 1] == n, 1)
            area = patch.sum() / (SS * SS)
            if area < SPECK:
                found.append((s, area, 0.0, 0.0, 0.0, False))
                continue
            room = ndimage.distance_transform_edt(patch)
            for again in range(6):                                  # a big sprawling area gets a number in each part of it
                at = np.unravel_index(int(np.argmax(room)), room.shape)
                if again and room[at] / SS < 0.62 * BIG_NUMBER + 4:
                    break
                found.append((s, area, float(room[at]) / SS, (ox + x0 + at[1] - 1) / SS, (oy + y0 + at[0] - 1) / SS, bool(again)))
                yy, xx = np.ogrid[:room.shape[0], :room.shape[1]]
                room[(yy - at[0]) ** 2 + (xx - at[1]) ** 2 < (SPREAD * SS) ** 2] = 0
    small_ids = np.zeros((box[1], box[0]), np.uint8)
    part = ids[::SS, ::SS]
    small_ids[oy // SS:oy // SS + part.shape[0], ox // SS:ox // SS + part.shape[1]] = part
    areas = {}
    for s, area, *_, extra in found:
        if not extra:
            areas[s] = areas.get(s, 0.0) + area
    slots_here = sorted(s for s, a in areas.items() if a >= SPECK and s in number_of_slot)
    labels, skipped = [], 0
    by_slot = {}
    for item in found:
        by_slot.setdefault(item[0], []).append(item)
    need_big, need_small = 0.62 * BIG_NUMBER + 4, 0.62 * SMALL_NUMBER + 3
    for s, items in by_slot.items():
        if s not in number_of_slot:
            continue
        number = number_of_slot[s]
        wide = 1.0 if number < 10 else 1.35
        items.sort(key=lambda it: -it[1])
        inside = leaders = 0
        waiting = []
        for _, area, room, x, y, _extra in items:
            if area < SPECK:
                skipped += 1
            elif room >= need_small * wide and inside < MOST_NUMBERS:
                size = BIG_NUMBER if room >= need_big * wide else SMALL_NUMBER
                labels.append({"number": number, "slot": s, "x": x, "y": y, "leader": False, "size": size, "room": room})
                inside += 1
            else:
                waiting.append((area, room, x, y))
        for area, room, x, y in waiting:
            if leaders < (MOST_LEADERS - 1 if inside else MOST_LEADERS) and room >= 1.5 and (not inside or area >= 4 * SPECK):
                labels.append({"number": number, "slot": s, "x": x, "y": y, "leader": True, "size": SMALL_NUMBER, "room": room})
                leaders += 1
            else:
                skipped += 1
    _place_leaders(labels, small_ids)
    skipped += sum(1 for lb in labels if lb["leader"] and "at" not in lb)
    if any(lb["leader"] and "at" not in lb for lb in labels):       # a colour must not lose its only number
        numbered = {lb["slot"] for lb in labels if not lb["leader"] or "at" in lb}
        for lb in labels:
            if lb["leader"] and "at" not in lb and lb["slot"] not in numbered:
                lb["leader"], lb["size"] = False, SMALL_NUMBER - 6
                numbered.add(lb["slot"])
                skipped -= 1
    labels = [lb for lb in labels if not lb["leader"] or "at" in lb]
    _draw_labels(image, labels)
    ys_, xs_ = np.nonzero(small_ids.any(axis=1))[0], np.nonzero(small_ids.any(axis=0))[0]
    x0, y0, x1, y1 = xs_[0], ys_[0], xs_[-1] + 1, ys_[-1] + 1
    for lb in labels:
        if lb["leader"]:
            x0, y0 = min(x0, lb["at"][0] - lb["r"]), min(y0, lb["at"][1] - lb["r"])
            x1, y1 = max(x1, lb["at"][0] + lb["r"]), max(y1, lb["at"][1] + lb["r"])
    bbox = (max(0, int(x0) - 8), max(0, int(y0) - 8), min(box[0], int(x1) + 9), min(box[1], int(y1) + 9))
    return {"key": key, "name": VIEW_NAMES[key], "image": image, "ids": small_ids, "labels": labels, "slots": slots_here,
            "skipped": skipped, "areas": areas, "bbox": bbox}


def _place_leaders(labels, ids):
    """Find a clear spot on the paper beside the model for each leader's number, as near its area as possible."""
    from scipy import ndimage
    todo = [lb for lb in labels if lb["leader"]]
    if not todo:
        return
    H, W = ids.shape
    clear = np.pad(ids == 0, 1)                                      # the paper's edge counts as taken
    room = ndimage.distance_transform_edt(clear)[1:-1, 1:-1]
    r = 0.72 * SMALL_NUMBER + 5
    ys, xs = np.nonzero(ids)
    cx, cy = (xs.mean(), ys.mean()) if len(xs) else (W / 2, H / 2)
    placed = []
    todo.sort(key=lambda lb: -math.hypot(lb["x"] - cx, lb["y"] - cy))          # outer ones first: they have the least choice
    for lb in todo:
        out = math.atan2(lb["y"] - cy, lb["x"] - cx)
        best = None
        for step in range(24):
            off = ((step + 1) // 2) * (1 if step % 2 else -1) * math.radians(15)
            dx, dy = math.cos(out + off), math.sin(out + off)
            t = 6.0
            while True:
                px, py = lb["x"] + dx * t, lb["y"] + dy * t
                if not (0 <= px < W and 0 <= py < H):
                    break
                if room[int(py), int(px)] >= r + 4 and all(math.hypot(px - qx, py - qy) >= 2 * r + 6 for qx, qy in placed):
                    cost = t * (1 + 0.15 * abs(off))
                    if best is None or cost < best[0]:
                        best = (cost, px, py)
                    break
                t += 4.0
        if best is not None:
            lb["at"] = (best[1], best[2])
            lb["r"] = r
            placed.append((best[1], best[2]))


def _draw_labels(image, labels):
    d = ImageDraw.Draw(image)
    for lb in labels:                                               # leader lines first, numbers on top
        if lb["leader"]:
            ax, ay = lb["at"]
            d.line([(lb["x"], lb["y"]), (ax, ay)], fill=INK, width=2)
            d.ellipse([lb["x"] - 4, lb["y"] - 4, lb["x"] + 4, lb["y"] + 4], fill=INK)
    for lb in labels:
        text = str(lb["number"])
        font = _font(lb["size"], True)
        if lb["leader"]:
            ax, ay = lb["at"]
            r = lb["r"] - 3
            d.ellipse([ax - r, ay - r, ax + r, ay + r], fill=(255, 255, 255), outline=INK, width=2)
            d.text((ax, ay), text, fill=INK, font=font, anchor="mm")
        else:
            r = max(4.0, min(0.6 * lb["size"] * (1.0 if lb["number"] < 10 else 1.3), lb["room"] - 3.5))
            d.ellipse([lb["x"] - r, lb["y"] - r, lb["x"] + r, lb["y"] + r], fill=(255, 255, 255))     # clears the thin shape lines only
            d.text((lb["x"], lb["y"]), text, fill=INK, font=font, anchor="mm")


# ----------------------------------------------------------------------------
# Which views, and the pages
# ----------------------------------------------------------------------------
def _angles(scene):
    flat = _flatness(scene)
    tilt = 18 + 26 * (1 - flat)                                     # squat things are looked at from higher up, so their tops show
    return {"front": (0.0, tilt), "back": (180.0, tilt), "above": (0.0, 90.0), "below": (0.0, -90.0),
            "left": (90.0, tilt), "right": (-90.0, tilt)}


def _strip(d, legend, width):
    """The paints again, small, along the top of a drawing page: where each goes [(x, row, paint)] and how many rows."""
    out, x, row = [], 0, 0
    num, small = _font(32, True), _font(27)
    for item in legend:
        w = 46 + d.textlength(str(item["number"]), font=num) + 12 + d.textlength(item["paint"], font=small) + 44
        if x + w > width + 40 and x > 0:
            x, row = 0, row + 1
        out.append((x, row, item))
        x += w
    return out, row + 1


def _layout(scene, keys, legend):
    """The drawing pages: two views to a page (one above the other, or side by side), the paper turned whichever way
    makes the drawings bigger. [{"size": (w, h), "top": y, "views": [(key, (x, y, w, h))]}]"""
    ang = _angles(scene)
    scratch = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    def scale(key, box):
        R = _view_matrix(*ang[key])
        p = scene.v[:: max(1, len(scene.v) // 20000)] @ R.T
        return min(box[2] / max(np.ptp(p[:, 0]), 1e-6), (box[3] - CAPTION) / max(np.ptp(p[:, 1]), 1e-6))
    pages = []
    for i in range(0, len(keys), 2):
        pair = keys[i:i + 2]
        best = None
        for size in (PAGE, (PAGE[1], PAGE[0])):
            wide = size[0] - 2 * M
            top = 186 + 52 * _strip(scratch, legend, wide)[1] + 24
            tall = size[1] - 140 - top
            gap = 40
            if len(pair) == 1:
                choices = [[(M, top, wide, tall)]]
            else:
                h2, w2 = (tall - gap) // 2, (wide - gap) // 2
                choices = [[(M, top, wide, h2), (M, top + h2 + gap, wide, h2)], [(M, top, w2, tall), (M + w2 + gap, top, w2, tall)]]
            for boxes in choices:
                sc = min(scale(k_, b_) for k_, b_ in zip(pair, boxes)) * (1.0 if size == PAGE else 0.9)     # upright paper unless
                if best is None or sc > best[0]:                                                            # turned is clearly better
                    best = (sc, {"size": size, "views": list(zip(pair, boxes))})
        pages.append(best[1])
    return pages


def choose_views(scene):
    """The views worth drawing, best first: front and back (from above instead for flat things), and from above when
    the top has colours of its own to paint."""
    flat = _flatness(scene)
    if flat <= 0.0:
        return ["above"], ["below", "front", "back", "left", "right"]
    return ["front", "back"], ["above", "left", "right", "below"]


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


class _Sheet:
    """Pages being written, remembering every word put on them (so the words can be checked)."""

    def __init__(self):
        self.pages, self.words = [], []
        self.d = None

    def new(self, size=PAGE):
        self.pages.append(Image.new("RGB", size, (255, 255, 255)))
        self.d = ImageDraw.Draw(self.pages[-1])
        return self.pages[-1]

    def text(self, xy, text, font, fill=INK, anchor="la"):
        self.words.append(str(text))
        self.d.text(xy, str(text), fill=fill, font=font, anchor=anchor)

    def para(self, x, y, text, font, width, fill=INK, lead=1.32):
        self.words.append(str(text))
        size = getattr(font, "size", 24)
        for row in _wrap(self.d, text, font, width):
            self.d.text((x, y), row, fill=fill, font=font)
            y += int(size * lead)
        return y


def _swatch(d, x, y, r, hex_):
    d.ellipse([x - r, y - r, x + r, y + r], fill=_rgb(hex_), outline=INK, width=3)


def _mesh(shown):
    """Solids [(slot, solid, name)] as one mesh standing on the table: (points, triangles, the filament of each point)."""
    from . import joints
    shown = [(slot, sol, name) for slot, sol, name in shown if not sol.is_empty()]
    if not shown:
        return None
    v, f, owner = joints.merged([sol for _, sol, _ in shown])
    return v, f, np.array([slot for slot, _, _ in shown], dtype=np.uint8)[owner]


def make(folder, title, verts, faces, slot_of_point, colours, about=""):
    """Write paint_guide.pdf and paint_guide.png into `folder`. Returns what happened: {"ok", "say", "file", "png",
    "pages", "legend", "views", "words"} (or ok False and a plain reason)."""
    scene = Scene(verts, faces, slot_of_point)
    legend = legend_for(scene.slots, colours)
    if len(legend) < 2:
        return {"ok": False, "say": "This model is all one colour, so there is nothing to number. Give the design a second "
                                    "colour first, then make the guide."}
    number_of_slot = {s: row["number"] for row in legend for s in row["slots"]}
    ang = _angles(scene)
    first, spare = choose_views(scene)
    # what each view shows, traced small and quick first, to choose the views worth a place on the page
    quick = {}

    def look(key):
        if key not in quick:
            quick[key] = trace(scene, key, *ang[key], (520, 400), number_of_slot)
        return quick[key]
    keys = list(first)
    seen_numbers = lambda ks: {number_of_slot[s] for k_ in ks for s in look(k_)["slots"]}       # noqa: E731
    if "above" in spare:                                            # from above too, when the top has enough of its own to paint
        top = look("above")
        if len({number_of_slot[s] for s in top["slots"]}) >= 2 and scene.span[1] >= 0.45 * scene.span[2]:
            keys.append("above")
    every = {number_of_slot[s] for s in scene.slots}
    for key in spare:                                               # a colour none of them shows: add the view that does
        if seen_numbers(keys) >= every:
            break
        if key not in keys and seen_numbers(keys + [key]) > seen_numbers(keys):
            keys.append(key)
    if keys == ["above"] and len({number_of_slot[s] for s in look("below")["slots"]}) >= 2:
        keys.append("below")                                        # a flat thing with colours on its underside too
    hidden = sorted(every - seen_numbers(keys))
    legend = [row for row in legend if row["number"] not in hidden]              # a colour that never shows needs no paint
    if len(legend) < 2:
        return {"ok": False, "say": "Only one colour shows on the outside of this model, so there is nothing to number."}
    if hidden:                                                      # number the paints 1, 2, 3... with no gaps
        for n, row in enumerate(legend, 1):
            row["number"] = n
        number_of_slot = {s: row["number"] for row in legend for s in row["slots"]}

    sheet = _Sheet()
    big, head, body, small, tiny = _font(72, True), _font(44, True), _font(32), _font(27), _font(23)
    wide = PAGE[0] - 2 * M
    # ---- page 1: the finished thing and the paints
    page = sheet.new()
    sheet.text((M, 96), title, big)
    sheet.text((M, 196), "Paint-by-numbers guide" + (f" · {about}" if about else ""), body, SOFT)
    box = (M, 270, wide, 960)
    sheet.d.rounded_rectangle([box[0], box[1], box[0] + box[2], box[1] + box[3]], 36, fill=PANEL)
    pic = colour_picture(scene, colours, (box[2] - 60, box[3] - 60))
    page.paste(pic, (box[0] + 30, box[1] + 30), pic)
    y = box[1] + box[3] + 44
    sheet.text((M, y), "Your paints", head)
    y += 78
    cols = 1 if len(legend) <= 4 else 2
    col_w = wide // cols
    rows = math.ceil(len(legend) / cols)
    row_h = 96
    for i, row in enumerate(legend):
        cx, cy = M + (i // rows) * col_w, y + (i % rows) * row_h
        _swatch(sheet.d, cx + 38, cy + 38, 34, row["hex"])
        sheet.text((cx + 118, cy + 38), str(row["number"]), _font(50, True), anchor="mm")
        sheet.text((cx + 166, cy + 2), row["name"].capitalize(), _font(33, True))
        sheet.text((cx + 166, cy + 44), "craft paint: " + row["paint"] + (" (or leave it bare on a white print)" if row["bare"] and cols == 1 else ""),
                   small, SOFT)
    y += rows * row_h + 26
    recipe = ", ".join(f"{row['number']} = {row['paint']}" for row in legend)
    sheet.d.rounded_rectangle([M, y, M + wide, y + 20], 10, fill=PANEL)
    y += 44
    y = sheet.para(M, y, f"Print the model in one light colour (white or cream), then paint: {recipe}.", _font(32, True), wide)
    y += 14
    tips = ("Turn the page for the line drawings: every area has the number of its paint. Paint the big areas first and the "
            "small details last, and let each colour dry before you paint the one beside it.")
    if any(row["bare"] for row in legend):
        tips += " A colour close to white can be left unpainted if you print in white."
    y = sheet.para(M, y, tips, small, wide, SOFT)
    sheet.text((M, PAGE[1] - 84), "The paint names are everyday colour names to help you choose: any acrylic craft paint in a "
               "colour like it will do.", tiny, SOFT)
    # ---- the line drawings
    views = []
    for plan in _layout(scene, keys, legend):
        pw, ph = plan["size"]
        page = sheet.new(plan["size"])
        sheet.text((M, 84), "Paint by number", _font(56, True))
        sheet.text((pw - M, 108), title, small, SOFT, anchor="ra")
        for x, row, item in _strip(sheet.d, legend, pw - 2 * M)[0]:              # the paints again, small, along the top
            yy = 186 + 52 * row
            _swatch(sheet.d, M + x + 17, yy + 19, 16, item["hex"])
            sheet.text((M + x + 46, yy), str(item["number"]), _font(32, True))
            sheet.text((M + x + 46 + sheet.d.textlength(str(item["number"]), font=_font(32, True)) + 12, yy + 3), item["paint"], small, SOFT)
        missed = 0
        for key, (bx, by, bw, bh) in plan["views"]:
            view = trace(scene, key, *ang[key], (bw, bh - CAPTION), number_of_slot)
            crop = view["image"].crop(view["bbox"])
            px, py = bx + (bw - crop.width) // 2, by + CAPTION + (bh - CAPTION - crop.height) // 2
            page.paste(crop, (px, py))
            view["on_page"] = (len(sheet.pages), px - view["bbox"][0], py - view["bbox"][1])
            sheet.text((bx, py - CAPTION + 6), view["name"], _font(36, True))
            views.append(view)
            missed += view["skipped"]
        foot = "Print the model in one light colour, then paint each area the colour of its number."
        if missed:
            foot += " Tiny bits with no number: copy the colour picture."
        sheet.para(M, ph - 100, foot, tiny, pw - 2 * M, SOFT)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pdf, png = folder / f"{FILE}.pdf", folder / f"{FILE}.png"
    try:
        sheet.pages[0].save(pdf, "PDF", resolution=DPI, save_all=True, append_images=sheet.pages[1:])
        preview(sheet.pages).save(png)
    except PermissionError:
        return {"ok": False, "say": "The paint guide is open in another program. Close it and try again."}
    n = len(legend)
    say = (f"Made {pdf.name}: {len(sheet.pages)} pages with {n} numbered paints. It is for a print in one light colour "
           "(white or cream) that you then paint by number.")
    return {"ok": True, "say": say, "file": pdf.name, "png": png.name, "path": pdf, "pages": len(sheet.pages),
            "legend": legend, "views": views, "words": sheet.words, "number_of_slot": number_of_slot}


def preview(pages):
    """All the pages side by side, small: the picture of the guide (PNG)."""
    gap = 24
    small = [pg.resize((pg.width // 2, pg.height // 2), Image.LANCZOS) for pg in pages]
    out = Image.new("RGB", (gap + sum(pg.width + gap for pg in small), max(pg.height for pg in small) + 2 * gap), (226, 221, 214))
    x = gap
    for pg in small:
        out.paste(pg, (x, gap))
        x += pg.width + gap
    return out


# ----------------------------------------------------------------------------
# From a tool's settings (tests, pictures) and from the open project (the server)
# ----------------------------------------------------------------------------
def for_template(template, settings, folder, title=None):
    """The guide for a tool with these settings, written into `folder` (never a project folder unless you give one)."""
    from . import makers
    made, output = makers.make(template, settings or {}, "3d", bed=(256.0, 256.0, 256.0))
    if output != "3d":
        return {"ok": False, "say": "This is a laser design, so there is nothing to paint by number."}
    got = _mesh(made.preview if made.preview is not None else made.solids)
    if got is None:
        return {"ok": False, "say": "There is nothing built to make a guide for yet."}
    t = makers.TEMPLATES[template]
    from . import colors
    return make(folder, title or t["title"], *got, made.palette or colors.SLOT_COLORS)


def for_project(result, name, folder):
    """What the page's button calls, for the open project's finished build. Never raises: anything it can't do comes
    back as {"ok": False, "say": plain words}."""
    try:
        if not name or result is None:
            return {"ok": False, "say": "Open a project first, and let it finish building."}
        if result.get("kind") != "maker":
            return {"ok": False, "say": "The paint guide is for things made with a tool from the Home page, where every colour is its own "
                                        "area. This project isn't one of those, so there are no colour areas to number."}
        if result.get("output") == "laser":
            return {"ok": False, "say": "This is a laser design, so there is nothing to paint by number."}
        j = result.get("jointed")
        if not j or j.get("verts") is None or not len(j.get("faces", [])):
            return {"ok": False, "say": "There is nothing built to make a guide for yet. Let the model finish building, then try again."}
        from . import colors, makers
        t = makers.TEMPLATES.get(result.get("template")) or {}
        title = str(name).replace("_", " ").strip().capitalize()
        about = t.get("title", "")
        out = make(folder, title, j["verts"], j["faces"], j["owner"], result.get("filaments") or colors.SLOT_COLORS,
                   about="" if about.lower() == title.lower() else about)
        return {k: out[k] for k in ("ok", "say", "file", "png", "pages") if k in out}
    except Exception:                                               # noqa: BLE001 - a button must never break the page
        return {"ok": False, "say": "I couldn't make the paint guide for this one. Nothing was changed."}
